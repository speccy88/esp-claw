/****************************************************************************
 * apps/mlearning/tflite-micro/micword_main.cc
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 ****************************************************************************/

/****************************************************************************
 * Included Files
 ****************************************************************************/

#include <nuttx/config.h>

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <mqueue.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>

#include <nuttx/audio/audio.h>

#include <lvgl/lvgl.h>

#include "examples/micro_speech/main/micro_features_generator.h"
#include "examples/micro_speech/main/micro_model_settings.h"

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

/****************************************************************************
 * External Data
 ****************************************************************************/

extern const unsigned char g_micword_model[];
extern const int g_micword_model_len;

/****************************************************************************
 * Pre-processor Definitions
 ****************************************************************************/

#define MICWORD_LCD_PATH            "/dev/lcd0"
#define MICWORD_AUDIO_PATH          "/dev/audio/pcm_in0"
#define MICWORD_DEFAULT_SECONDS     600
#define MICWORD_TICK_MS             100
#define MICWORD_IDLE_UI_MS          10000
#define MICWORD_BUSY_UI_MS          1000
#define MICWORD_ARMING_MS           2500
#define MICWORD_INFER_INTERVAL_MS   1000
#define MICWORD_DETECT_SUPPRESS_MS  3500
#define MICWORD_SAMPLE_RATE         16000
#define MICWORD_AUDIO_CHANNELS      4
#define MICWORD_AUDIO_BITS          16
#define MICWORD_AUDIO_POLL_MAX      4
#define MICWORD_CAPTURE_MS          1000
#define MICWORD_PRETRIGGER_MS       220
#define MICWORD_CAPTURE_SAMPLES \
  ((MICWORD_SAMPLE_RATE * MICWORD_CAPTURE_MS) / 1000)
#define MICWORD_PRETRIGGER_SAMPLES \
  ((MICWORD_SAMPLE_RATE * MICWORD_PRETRIGGER_MS) / 1000)
#define MICWORD_POST_TRIGGER_SAMPLES \
  (MICWORD_CAPTURE_SAMPLES - MICWORD_PRETRIGGER_SAMPLES)
#define MICWORD_NOISE_MIN           24
#define MICWORD_TRIGGER_MIN_AVG     100
#define MICWORD_TRIGGER_MIN_PEAK    6000
#define MICWORD_TRIGGER_AVG_MUL     2
#define MICWORD_TRIGGER_PEAK_MUL    12
#define MICWORD_HOLDOFF_MS          1800
#define MICWORD_TRIGGER_BUFFERS     3
#define MICWORD_DISPLAY_FS          4096
#define MICWORD_TENSOR_ARENA        (48 * 1024)
#define MICWORD_ARENA_ALIGN         16
#define MICWORD_BAR_W               316
#define MICWORD_BAR_H               22
#define MICWORD_DETECT_MIN_SCORE    0.30f
#define MICWORD_DETECT_MARGIN       0.05f
#define MICWORD_DETECT_MIN_AVG      20
#define MICWORD_DETECT_MIN_PEAK     80
#define MICWORD_DETECT_FAST_SCORE   0.65f
#define MICWORD_DETECT_CONFIRM      2
#define MICWORD_SPIKE_LIMIT         32760
#define MICWORD_OUTLIER_MIN_LIMIT   1024
#define MICWORD_OUTLIER_AVG_MUL     64
#define MICWORD_MODEL_TARGET_AVG    800
#define MICWORD_MODEL_MAX_GAIN      64

#if LV_FONT_UNSCII_16
#  define MICWORD_TEXT_FONT         (&lv_font_unscii_16)
#else
#  define MICWORD_TEXT_FONT         LV_FONT_DEFAULT
#endif

/****************************************************************************
 * Private Types
 ****************************************************************************/

enum micword_gate_state_e
{
  MICWORD_GATE_IDLE = 0,
  MICWORD_GATE_CAPTURING,
  MICWORD_GATE_READY,
  MICWORD_GATE_RUNNING
};

struct micword_audio_stats_s
{
  uint32_t average_abs;
  uint32_t peak_abs;
  uint32_t noise_floor;
  uint32_t trigger_avg;
  uint32_t trigger_peak;
  uint32_t buffers_seen;
  uint32_t triggers_seen;
  uint32_t channel_average[MICWORD_AUDIO_CHANNELS];
  uint32_t channel_peak[MICWORD_AUDIO_CHANNELS];
  int active_channel;
};

struct micword_audio_s
{
  int fd;
  mqd_t mq;
  char mqname[16];
  FAR struct ap_buffer_s **buffers;
  struct ap_buffer_info_s buffer_info;
  struct micword_audio_stats_s stats;
  enum micword_gate_state_e gate;
  int16_t pretrigger[MICWORD_PRETRIGGER_SAMPLES];
  int16_t capture[MICWORD_CAPTURE_SAMPLES];
  size_t pretrigger_write;
  size_t pretrigger_filled;
  size_t capture_count;
  size_t rolling_write;
  size_t rolling_filled;
  uint32_t last_inference_ms;
  uint32_t ignore_until_ms;
  uint8_t loud_buffers;
  bool ready;
  bool started;
  bool queued;
  bool complete;
  bool capture_ready;
  int error;
};

struct micword_result_s
{
  float scores[kCategoryCount];
  const char *label;
  int index;
  int model_bytes;
  int arena_bytes;
  int schema_version;
  bool valid;
  bool heard_word;
};

struct micword_energy_s
{
  uint32_t average_abs;
  uint32_t peak_abs;
};

static FAR const char *micword_word_upper(int index)
{
  return index == 2 ? "YES" : "NO";
}

struct micword_text_s
{
  FAR lv_obj_t *label[2];
  int count;
};

struct micword_ui_s
{
  struct micword_text_s state;
  struct micword_text_s word;
  struct micword_text_s score;
  struct micword_text_s gate;
  FAR lv_obj_t *bar;
  FAR lv_obj_t *bar_fill;
};

/****************************************************************************
 * Private Data
 ****************************************************************************/

alignas(MICWORD_ARENA_ALIGN)
static uint8_t g_micword_tensor_arena[MICWORD_TENSOR_ARENA];
static Features g_micword_features;
static int16_t g_micword_infer_audio[MICWORD_CAPTURE_SAMPLES];

/****************************************************************************
 * Private Functions
 ****************************************************************************/

static uint32_t micword_millis(void)
{
  struct timespec ts;

  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint32_t)(ts.tv_sec * 1000 + ts.tv_nsec / 1000000);
}

static int micword_duration(int argc, FAR char *argv[])
{
  FAR char *endptr;
  long seconds;

  if (argc < 2)
    {
      return MICWORD_DEFAULT_SECONDS;
    }

  seconds = strtol(argv[1], &endptr, 10);
  if (*endptr != '\0' || seconds < 0)
    {
      printf("usage: %s [seconds]\n", argv[0]);
      printf("       seconds=0 keeps listening forever\n");
      return -EINVAL;
    }

  return (int)seconds;
}

static bool micword_debug_enabled(int argc, FAR char *argv[])
{
  return argc > 2 && strcmp(argv[2], "debug") == 0;
}

static uint32_t micword_max_u32(uint32_t a, uint32_t b)
{
  return a > b ? a : b;
}

static int16_t micword_get_s16le(FAR const uint8_t *sample)
{
  uint16_t value;

  value = (uint16_t)sample[0] | ((uint16_t)sample[1] << 8);
  return (int16_t)value;
}

static uint32_t micword_abs_s32(int32_t value)
{
  return value < 0 ? (uint32_t)-value : (uint32_t)value;
}

static int16_t micword_deglitch_sample(int16_t sample)
{
  if (sample <= -MICWORD_SPIKE_LIMIT || sample >= MICWORD_SPIKE_LIMIT)
    {
      return 0;
    }

  return sample;
}

static void micword_store_rolling_sample(FAR struct micword_audio_s *audio,
                                         int16_t sample)
{
  audio->capture[audio->rolling_write] = sample;
  audio->rolling_write++;
  if (audio->rolling_write >= MICWORD_CAPTURE_SAMPLES)
    {
      audio->rolling_write = 0;
    }

  if (audio->rolling_filled < MICWORD_CAPTURE_SAMPLES)
    {
      audio->rolling_filled++;
    }
}

static void micword_copy_rolling_audio(FAR const struct micword_audio_s *audio,
                                       FAR int16_t *output)
{
  size_t start;
  size_t i;

  if (audio->rolling_filled < MICWORD_CAPTURE_SAMPLES)
    {
      size_t missing = MICWORD_CAPTURE_SAMPLES - audio->rolling_filled;

      for (i = 0; i < missing; i++)
        {
          output[i] = 0;
        }

      for (i = 0; i < audio->rolling_filled; i++)
        {
          output[missing + i] = audio->capture[i];
        }

      return;
    }

  start = audio->rolling_write;
  for (i = 0; i < MICWORD_CAPTURE_SAMPLES; i++)
    {
      size_t index = start + i;

      if (index >= MICWORD_CAPTURE_SAMPLES)
        {
          index -= MICWORD_CAPTURE_SAMPLES;
        }

      output[i] = audio->capture[index];
    }
}

static void micword_prepare_infer_audio(FAR const int16_t *input,
                                        FAR int16_t *output,
                                        uint32_t gain)
{
  int i;

  for (i = 0; i < MICWORD_CAPTURE_SAMPLES; i++)
    {
      int32_t sample = (int32_t)input[i] * (int32_t)gain;

      if (sample > INT16_MAX)
        {
          sample = INT16_MAX;
        }
      else if (sample < INT16_MIN)
        {
          sample = INT16_MIN;
        }

      output[i] = (int16_t)sample;
    }
}

static uint32_t micword_model_gain(
  FAR const struct micword_energy_s *energy)
{
  uint32_t gain;

  if (energy->average_abs == 0)
    {
      return 1;
    }

  gain = (MICWORD_MODEL_TARGET_AVG + energy->average_abs / 2) /
         energy->average_abs;
  if (gain < 1)
    {
      gain = 1;
    }
  else if (gain > MICWORD_MODEL_MAX_GAIN)
    {
      gain = MICWORD_MODEL_MAX_GAIN;
    }

  return gain;
}

static void micword_measure_energy(FAR const int16_t *samples,
                                   size_t count,
                                   FAR struct micword_energy_s *energy)
{
  uint64_t total_abs = 0;
  uint32_t peak_abs = 0;
  size_t i;

  for (i = 0; i < count; i++)
    {
      uint32_t magnitude = micword_abs_s32(samples[i]);

      if (magnitude > peak_abs)
        {
          peak_abs = magnitude;
        }

      total_abs += magnitude;
    }

  energy->average_abs = count == 0 ? 0 : (uint32_t)(total_abs / count);
  energy->peak_abs = peak_abs;
}

static void micword_push_pretrigger(FAR struct micword_audio_s *audio,
                                    int16_t sample)
{
  audio->pretrigger[audio->pretrigger_write] = sample;
  audio->pretrigger_write++;
  if (audio->pretrigger_write >= MICWORD_PRETRIGGER_SAMPLES)
    {
      audio->pretrigger_write = 0;
    }

  if (audio->pretrigger_filled < MICWORD_PRETRIGGER_SAMPLES)
    {
      audio->pretrigger_filled++;
    }
}

static void micword_copy_pretrigger(FAR struct micword_audio_s *audio)
{
  size_t missing;
  size_t start;
  size_t i;

  audio->capture_count = 0;

  if (audio->pretrigger_filled < MICWORD_PRETRIGGER_SAMPLES)
    {
      missing = MICWORD_PRETRIGGER_SAMPLES - audio->pretrigger_filled;
      for (i = 0; i < missing; i++)
        {
          audio->capture[audio->capture_count++] = 0;
        }
    }

  if (audio->pretrigger_filled == MICWORD_PRETRIGGER_SAMPLES)
    {
      start = audio->pretrigger_write;
    }
  else
    {
      start = 0;
    }

  for (i = 0; i < audio->pretrigger_filled; i++)
    {
      size_t index = start + i;

      if (index >= MICWORD_PRETRIGGER_SAMPLES)
        {
          index -= MICWORD_PRETRIGGER_SAMPLES;
        }

      audio->capture[audio->capture_count++] = audio->pretrigger[index];
    }
}

static void micword_append_capture(FAR struct micword_audio_s *audio,
                                   int16_t sample)
{
  if (audio->gate != MICWORD_GATE_CAPTURING || audio->capture_ready)
    {
      return;
    }

  if (audio->capture_count < MICWORD_CAPTURE_SAMPLES)
    {
      audio->capture[audio->capture_count++] = sample;
    }

  if (audio->capture_count >= MICWORD_CAPTURE_SAMPLES)
    {
      audio->capture_ready = true;
      audio->gate = MICWORD_GATE_READY;
      printf("micword: capture ready samples=%u post=%u\n",
             MICWORD_CAPTURE_SAMPLES, MICWORD_POST_TRIGGER_SAMPLES);
    }
}

static void micword_update_noise_floor(FAR struct micword_audio_s *audio)
{
  uint32_t average = audio->stats.average_abs;

  if (average < MICWORD_NOISE_MIN)
    {
      average = MICWORD_NOISE_MIN;
    }

  if (audio->stats.noise_floor == 0)
    {
      audio->stats.noise_floor = average;
    }
  else
    {
      audio->stats.noise_floor =
        (audio->stats.noise_floor * 31 + average) / 32;
    }
}

static void micword_refresh_trigger(FAR struct micword_audio_s *audio)
{
  uint32_t floor = micword_max_u32(audio->stats.noise_floor,
                                  MICWORD_NOISE_MIN);

  audio->stats.trigger_avg =
    micword_max_u32(MICWORD_TRIGGER_MIN_AVG,
                    floor * MICWORD_TRIGGER_AVG_MUL);
  audio->stats.trigger_peak =
    micword_max_u32(MICWORD_TRIGGER_MIN_PEAK,
                    floor * MICWORD_TRIGGER_PEAK_MUL);
}

static void micword_start_capture(FAR struct micword_audio_s *audio,
                                  uint32_t now_ms)
{
  micword_copy_pretrigger(audio);
  audio->gate = MICWORD_GATE_CAPTURING;
  audio->capture_ready = false;
  audio->stats.triggers_seen++;
  audio->ignore_until_ms = now_ms + MICWORD_HOLDOFF_MS;
  audio->loud_buffers = 0;

  printf("micword: trigger #%lu avg=%lu peak=%lu noise=%lu channel=%d\n",
         (unsigned long)audio->stats.triggers_seen,
         (unsigned long)audio->stats.average_abs,
         (unsigned long)audio->stats.peak_abs,
         (unsigned long)audio->stats.noise_floor,
         audio->stats.active_channel);
}

static void micword_process_audio(FAR struct micword_audio_s *audio,
                                  FAR const struct ap_buffer_s *apb)
{
  FAR const uint8_t *samples;
  uint64_t channel_abs[MICWORD_AUDIO_CHANNELS];
  uint32_t channel_peak[MICWORD_AUDIO_CHANNELS];
  uint64_t total_abs;
  uint32_t selected_average;
  uint32_t outlier_limit;
  uint32_t peak;
  uint32_t frames;
  uint32_t frame;
  int best_channel;
  int ch;

  if (apb == NULL || apb->samp == NULL ||
      apb->nbytes < MICWORD_AUDIO_CHANNELS * 2)
    {
      return;
    }

  samples = apb->samp;
  frames = apb->nbytes / (MICWORD_AUDIO_CHANNELS * 2);
  if (frames == 0)
    {
      return;
    }

  memset(channel_abs, 0, sizeof(channel_abs));
  memset(channel_peak, 0, sizeof(channel_peak));

  for (frame = 0; frame < frames; frame++)
    {
      for (ch = 0; ch < MICWORD_AUDIO_CHANNELS; ch++)
        {
          int16_t sample = micword_get_s16le(
            &samples[(frame * MICWORD_AUDIO_CHANNELS + ch) * 2]);
          uint32_t magnitude;

          sample = micword_deglitch_sample(sample);
          magnitude = micword_abs_s32(sample);
          channel_abs[ch] += magnitude;
          if (magnitude > channel_peak[ch])
            {
              channel_peak[ch] = magnitude;
            }
        }
    }

  best_channel = 0;
  for (ch = 1; ch < MICWORD_AUDIO_CHANNELS; ch++)
    {
      audio->stats.channel_average[ch - 1] =
        (uint32_t)(channel_abs[ch - 1] / frames);
      audio->stats.channel_peak[ch - 1] = channel_peak[ch - 1];

      if (channel_abs[ch] > channel_abs[best_channel])
        {
          best_channel = ch;
        }
    }

  audio->stats.channel_average[MICWORD_AUDIO_CHANNELS - 1] =
    (uint32_t)(channel_abs[MICWORD_AUDIO_CHANNELS - 1] / frames);
  audio->stats.channel_peak[MICWORD_AUDIO_CHANNELS - 1] =
    channel_peak[MICWORD_AUDIO_CHANNELS - 1];

  selected_average = (uint32_t)(channel_abs[best_channel] / frames);
  outlier_limit = selected_average * MICWORD_OUTLIER_AVG_MUL;
  if (outlier_limit < MICWORD_OUTLIER_MIN_LIMIT)
    {
      outlier_limit = MICWORD_OUTLIER_MIN_LIMIT;
    }

  total_abs = 0;
  peak = 0;

  for (frame = 0; frame < frames; frame++)
    {
      int16_t sample = micword_get_s16le(
        &samples[(frame * MICWORD_AUDIO_CHANNELS + best_channel) * 2]);
      sample = micword_deglitch_sample(sample);
      uint32_t magnitude = micword_abs_s32(sample);

      if (magnitude > outlier_limit)
        {
          sample = 0;
          magnitude = 0;
        }

      if (magnitude > peak)
        {
          peak = magnitude;
        }

      total_abs += magnitude;
      micword_store_rolling_sample(audio, sample);
    }

  audio->stats.active_channel = best_channel;
  audio->stats.average_abs = (uint32_t)(total_abs / frames);
  audio->stats.peak_abs = peak;
  audio->stats.buffers_seen++;

  if (audio->gate == MICWORD_GATE_IDLE)
    {
      if (audio->stats.noise_floor == 0)
        {
          micword_update_noise_floor(audio);
        }

      micword_refresh_trigger(audio);
      if (audio->stats.average_abs < audio->stats.trigger_avg)
        {
          audio->loud_buffers = 0;
          micword_update_noise_floor(audio);
          micword_refresh_trigger(audio);
        }
    }
}

static int micword_audio_enqueue(FAR struct micword_audio_s *audio,
                                 FAR struct ap_buffer_s *apb)
{
  struct audio_buf_desc_s desc;
  int ret;

  if (audio == NULL || apb == NULL)
    {
      return -EINVAL;
    }

  apb->nbytes = apb->nmaxbytes;
  apb->curbyte = 0;
  apb->flags = 0;

  memset(&desc, 0, sizeof(desc));
  desc.numbytes = apb->nbytes;
  desc.u.buffer = apb;

  ret = ioctl(audio->fd, AUDIOIOC_ENQUEUEBUFFER, (unsigned long)&desc);
  if (ret < 0)
    {
      audio->error = errno;
      return -errno;
    }

  audio->queued = true;
  return OK;
}

static int micword_audio_alloc_buffers(FAR struct micword_audio_s *audio)
{
  struct audio_buf_desc_s desc;
  int ret;
  int i;

  audio->buffers = (FAR struct ap_buffer_s **)calloc(
    audio->buffer_info.nbuffers, sizeof(FAR struct ap_buffer_s *));
  if (audio->buffers == NULL)
    {
      audio->error = ENOMEM;
      return -ENOMEM;
    }

  for (i = 0; i < audio->buffer_info.nbuffers; i++)
    {
      memset(&desc, 0, sizeof(desc));
      desc.numbytes = audio->buffer_info.buffer_size;
      desc.u.pbuffer = &audio->buffers[i];

      ret = ioctl(audio->fd, AUDIOIOC_ALLOCBUFFER, (unsigned long)&desc);
      if (ret < 0 || audio->buffers[i] == NULL)
        {
          audio->error = ret < 0 ? errno : ENOMEM;
          return audio->error == ENOMEM ? -ENOMEM : -audio->error;
        }
    }

  return OK;
}

static void micword_audio_free_buffers(FAR struct micword_audio_s *audio)
{
  struct audio_buf_desc_s desc;
  int i;

  if (audio == NULL || audio->buffers == NULL)
    {
      return;
    }

  for (i = 0; i < audio->buffer_info.nbuffers; i++)
    {
      if (audio->buffers[i] != NULL)
        {
          memset(&desc, 0, sizeof(desc));
          desc.u.buffer = audio->buffers[i];
          ioctl(audio->fd, AUDIOIOC_FREEBUFFER, (unsigned long)&desc);
          audio->buffers[i] = NULL;
        }
    }

  free(audio->buffers);
  audio->buffers = NULL;
}

static int micword_audio_start(FAR struct micword_audio_s *audio)
{
  struct audio_caps_desc_s cap_desc;
  struct mq_attr attr;
  int ret;
  int i;

  memset(audio, 0, sizeof(*audio));
  audio->fd = -1;
  audio->mq = (mqd_t)-1;
  audio->gate = MICWORD_GATE_IDLE;
  snprintf(audio->mqname, sizeof(audio->mqname), "/mw%ld", (long)getpid());

  audio->fd = open(MICWORD_AUDIO_PATH, O_RDONLY);
  if (audio->fd < 0)
    {
      audio->error = errno;
      return -errno;
    }

  ret = ioctl(audio->fd, AUDIOIOC_RESERVE, 0);
  if (ret < 0)
    {
      audio->error = errno;
      return -errno;
    }

  memset(&cap_desc, 0, sizeof(cap_desc));
  cap_desc.caps.ac_len = sizeof(struct audio_caps_s);
  cap_desc.caps.ac_type = AUDIO_TYPE_INPUT;
  cap_desc.caps.ac_channels = MICWORD_AUDIO_CHANNELS;
  cap_desc.caps.ac_controls.hw[0] = MICWORD_SAMPLE_RATE;
  cap_desc.caps.ac_controls.b[2] = MICWORD_AUDIO_BITS;
  cap_desc.caps.ac_subtype = AUDIO_FMT_PCM;

  ret = ioctl(audio->fd, AUDIOIOC_CONFIGURE, (unsigned long)&cap_desc);
  if (ret < 0)
    {
      audio->error = errno;
      return -errno;
    }

  mq_unlink(audio->mqname);
  memset(&attr, 0, sizeof(attr));
  attr.mq_maxmsg = CONFIG_PREALLOC_MQ_MSGS;
  attr.mq_msgsize = sizeof(struct audio_msg_s);
  attr.mq_flags = O_NONBLOCK;

  audio->mq = mq_open(audio->mqname, O_CREAT | O_RDWR | O_NONBLOCK,
                      0666, &attr);
  if (audio->mq == (mqd_t)-1)
    {
      audio->error = errno;
      return -errno;
    }

  mq_setattr(audio->mq, &attr, NULL);

  ret = ioctl(audio->fd, AUDIOIOC_REGISTERMQ, (unsigned long)audio->mq);
  if (ret < 0)
    {
      audio->error = errno;
      return -errno;
    }

  ret = ioctl(audio->fd, AUDIOIOC_GETBUFFERINFO,
              (unsigned long)&audio->buffer_info);
  if (ret < 0 || audio->buffer_info.nbuffers == 0 ||
      audio->buffer_info.buffer_size == 0)
    {
      audio->buffer_info.nbuffers = CONFIG_AUDIO_NUM_BUFFERS;
      audio->buffer_info.buffer_size = CONFIG_AUDIO_BUFFER_NUMBYTES;
    }

  ret = micword_audio_alloc_buffers(audio);
  if (ret < 0)
    {
      return ret;
    }

  for (i = 0; i < audio->buffer_info.nbuffers; i++)
    {
      ret = micword_audio_enqueue(audio, audio->buffers[i]);
      if (ret < 0)
        {
          return ret;
        }
    }

  ret = ioctl(audio->fd, AUDIOIOC_START, 0);
  if (ret < 0)
    {
      audio->error = errno;
      return -errno;
    }

  audio->ready = true;
  audio->started = true;
  audio->ignore_until_ms = micword_millis() + MICWORD_ARMING_MS;
  return OK;
}

static void micword_audio_stop(FAR struct micword_audio_s *audio)
{
  if (audio == NULL)
    {
      return;
    }

  if (audio->fd >= 0 && (audio->started || audio->queued))
    {
      ioctl(audio->fd, AUDIOIOC_STOP, 0);
      audio->started = false;
      audio->queued = false;
    }

  if (audio->fd >= 0 && audio->mq != (mqd_t)-1)
    {
      ioctl(audio->fd, AUDIOIOC_UNREGISTERMQ, (unsigned long)audio->mq);
    }

  micword_audio_free_buffers(audio);

  if (audio->fd >= 0)
    {
      ioctl(audio->fd, AUDIOIOC_RELEASE, 0);
      close(audio->fd);
      audio->fd = -1;
    }

  if (audio->mq != (mqd_t)-1)
    {
      mq_close(audio->mq);
      mq_unlink(audio->mqname);
      audio->mq = (mqd_t)-1;
    }
}

static int micword_audio_poll(FAR struct micword_audio_s *audio)
{
  struct audio_msg_s msg;
  unsigned int prio;
  int updates = 0;
  int received = 0;
  int ret;

  if (audio == NULL || !audio->ready || audio->mq == (mqd_t)-1)
    {
      return 0;
    }

  for (; received < MICWORD_AUDIO_POLL_MAX; received++)
    {
      struct timespec now;

      clock_gettime(CLOCK_REALTIME, &now);
      ret = mq_timedreceive(audio->mq, (FAR char *)&msg, sizeof(msg), &prio,
                            &now);
      if (ret < 0)
        {
          if (errno == EAGAIN || errno == ETIMEDOUT)
            {
              break;
            }

          audio->error = errno;
          audio->ready = false;
          break;
        }

      if (ret != sizeof(msg))
        {
          continue;
        }

      switch (msg.msg_id)
        {
          case AUDIO_MSG_DEQUEUE:
            if (msg.u.ptr != NULL)
              {
                FAR struct ap_buffer_s *apb =
                  (FAR struct ap_buffer_s *)msg.u.ptr;

                micword_process_audio(audio, apb);
                updates++;

                if (audio->started)
                  {
                    micword_audio_enqueue(audio, apb);
                  }
              }
            break;

          case AUDIO_MSG_COMPLETE:
            audio->complete = true;
            audio->started = false;
            audio->queued = false;
            break;

          default:
            break;
        }
    }

  return updates;
}

static int micword_model_init(FAR tflite::MicroInterpreter *interpreter,
                              FAR struct micword_result_s *result)
{
  FAR const tflite::Model *model;
  FAR TfLiteTensor *input;
  FAR TfLiteTensor *output;

  memset(result, 0, sizeof(*result));
  model = tflite::GetModel(g_micword_model);
  result->model_bytes = g_micword_model_len;
  result->arena_bytes = MICWORD_TENSOR_ARENA;
  result->schema_version = model->version();

  if (interpreter->AllocateTensors() != kTfLiteOk)
    {
      printf("micword: AllocateTensors failed\n");
      return -ENOMEM;
    }

  input = interpreter->input(0);
  output = interpreter->output(0);
  if (input == NULL || output == NULL)
    {
      printf("micword: missing model tensors\n");
      return -EINVAL;
    }

  if (input->type != kTfLiteInt8 || output->type != kTfLiteInt8 ||
      input->dims->size != 2 || input->dims->data[0] != 1 ||
      input->dims->data[1] != kFeatureElementCount ||
      output->dims->size != 2 || output->dims->data[0] != 1 ||
      output->dims->data[1] != kCategoryCount)
    {
      printf("micword: unexpected tensor shape/type\n");
      printf("micword: input dims=%d [%d,%d] type=%d output [%d,%d] type=%d\n",
             input->dims->size,
             input->dims->size > 0 ? input->dims->data[0] : -1,
             input->dims->size > 1 ? input->dims->data[1] : -1,
             input->type,
             output->dims->size > 0 ? output->dims->data[0] : -1,
             output->dims->size > 1 ? output->dims->data[1] : -1,
             output->type);
      return -EINVAL;
    }

  if (InitializeMicroFeatures() != kTfLiteOk)
    {
      printf("micword: InitializeMicroFeatures failed\n");
      return -EINVAL;
    }

  printf("micword: model=%d bytes schema=%d arena=%d input=%d labels=%d\n",
         result->model_bytes, result->schema_version,
         result->arena_bytes, kFeatureElementCount, kCategoryCount);
  return OK;
}

static int micword_run_inference(FAR tflite::MicroInterpreter *interpreter,
                                 FAR const int16_t *samples,
                                 uint32_t model_gain,
                                 FAR struct micword_result_s *result)
{
  FAR TfLiteTensor *input;
  FAR TfLiteTensor *output;
  float best_score = -1.0f;
  float word_score;
  int word_index;
  int other_word_index;
  int best_index = 0;
  int i;

  result->heard_word = false;
  micword_prepare_infer_audio(samples, g_micword_infer_audio, model_gain);
  if (GenerateFeatures(g_micword_infer_audio, MICWORD_CAPTURE_SAMPLES,
                       &g_micword_features) != kTfLiteOk)
    {
      printf("micword: GenerateFeatures failed\n");
      result->valid = false;
      return -EINVAL;
    }

  input = interpreter->input(0);
  memcpy(input->data.int8, &g_micword_features[0][0],
         kFeatureElementCount);

  if (interpreter->Invoke() != kTfLiteOk)
    {
      printf("micword: Invoke failed\n");
      result->valid = false;
      return -EIO;
    }

  output = interpreter->output(0);
  for (i = 0; i < kCategoryCount; i++)
    {
      result->scores[i] =
        ((float)output->data.int8[i] - (float)output->params.zero_point) *
        output->params.scale;
      if (result->scores[i] > best_score)
        {
          best_score = result->scores[i];
          best_index = i;
        }
    }

  word_index = result->scores[2] >= result->scores[3] ? 2 : 3;
  other_word_index = word_index == 2 ? 3 : 2;
  word_score = result->scores[word_index];

  if (word_score >= MICWORD_DETECT_MIN_SCORE &&
      word_score > result->scores[1] + MICWORD_DETECT_MARGIN &&
      word_score > result->scores[other_word_index] + MICWORD_DETECT_MARGIN)
    {
      result->index = word_index;
      result->label = micword_word_upper(word_index);
      result->heard_word = true;
    }
  else
    {
      result->index = best_index;
      result->label = kCategoryLabels[best_index];
    }

  result->valid = true;
  return OK;
}

static bool micword_has_detection_energy(
  FAR const struct micword_energy_s *energy)
{
  return energy->average_abs >= MICWORD_DETECT_MIN_AVG &&
         energy->peak_abs >= MICWORD_DETECT_MIN_PEAK;
}

static void micword_style_screen(FAR lv_obj_t *scr)
{
  lv_obj_clean(scr);
  lv_obj_set_style_bg_color(scr, lv_color_white(), 0);
  lv_obj_set_style_bg_opa(scr, LV_OPA_COVER, 0);
  lv_obj_set_style_pad_all(scr, 0, 0);
}

static void micword_text_set(FAR struct micword_text_s *text,
                             FAR const char *value)
{
  int i;

  for (i = 0; i < text->count; i++)
    {
      lv_label_set_text(text->label[i], value);
    }
}

static void micword_make_text(FAR lv_obj_t *parent,
                              FAR struct micword_text_s *text,
                              FAR const char *value,
                              lv_align_t align, int32_t x, int32_t y,
                              int32_t width, bool thick)
{
  int copies = thick ? 2 : 1;
  int i;

  memset(text, 0, sizeof(*text));
  text->count = copies;

  for (i = 0; i < copies; i++)
    {
      text->label[i] = lv_label_create(parent);
      lv_label_set_text(text->label[i], value);
      lv_obj_set_style_text_color(text->label[i], lv_color_black(), 0);
      lv_obj_set_style_text_font(text->label[i], MICWORD_TEXT_FONT, 0);
      lv_obj_set_style_text_letter_space(text->label[i], 0, 0);
      lv_obj_set_style_bg_color(text->label[i], lv_color_white(), 0);
      lv_obj_set_style_bg_opa(text->label[i], LV_OPA_COVER, 0);

      if (width > 0)
        {
          lv_obj_set_width(text->label[i], width);
          lv_label_set_long_mode(text->label[i], LV_LABEL_LONG_CLIP);
          lv_obj_set_style_text_align(text->label[i], LV_TEXT_ALIGN_CENTER, 0);
        }

      lv_obj_align(text->label[i], align, x + i, y);
    }
}

static FAR lv_obj_t *micword_make_box(FAR lv_obj_t *parent,
                                      int32_t x, int32_t y,
                                      int32_t width, int32_t height,
                                      int32_t border)
{
  FAR lv_obj_t *box = lv_obj_create(parent);

  lv_obj_set_pos(box, x, y);
  lv_obj_set_size(box, width, height);
  lv_obj_clear_flag(box, LV_OBJ_FLAG_SCROLLABLE);
  lv_obj_set_style_bg_color(box, lv_color_white(), 0);
  lv_obj_set_style_bg_opa(box, LV_OPA_COVER, 0);
  lv_obj_set_style_border_color(box, lv_color_black(), 0);
  lv_obj_set_style_border_width(box, border, 0);
  lv_obj_set_style_radius(box, 0, 0);
  lv_obj_set_style_pad_all(box, 0, 0);

  return box;
}

static FAR lv_obj_t *micword_make_fill(FAR lv_obj_t *parent,
                                       int32_t x, int32_t y,
                                       int32_t width, int32_t height)
{
  FAR lv_obj_t *fill = lv_obj_create(parent);

  lv_obj_set_pos(fill, x, y);
  lv_obj_set_size(fill, width, height);
  lv_obj_clear_flag(fill, LV_OBJ_FLAG_SCROLLABLE);
  lv_obj_set_style_bg_color(fill, lv_color_black(), 0);
  lv_obj_set_style_bg_opa(fill, LV_OPA_COVER, 0);
  lv_obj_set_style_border_width(fill, 0, 0);
  lv_obj_set_style_radius(fill, 0, 0);
  lv_obj_set_style_pad_all(fill, 0, 0);

  return fill;
}

static int micword_create_ui(FAR struct micword_ui_s *ui)
{
  FAR lv_obj_t *scr = lv_screen_active();
  FAR lv_obj_t *box;

  if (scr == NULL)
    {
      return -ENODEV;
    }

  memset(ui, 0, sizeof(*ui));
  micword_style_screen(scr);

  micword_make_text(scr, &ui->state, "MIC WORD", LV_ALIGN_TOP_MID,
                    0, 8, 360, true);
  micword_make_text(scr, &ui->score, "SAY YES OR NO", LV_ALIGN_TOP_MID,
                    0, 34, 360, false);

  box = micword_make_box(scr, 30, 76, 340, 104, 4);
  micword_make_text(box, &ui->word, "LISTEN", LV_ALIGN_CENTER,
                    0, -2, 310, true);

  ui->bar = micword_make_box(scr, 42, 198, MICWORD_BAR_W,
                             MICWORD_BAR_H, 3);
  ui->bar_fill = micword_make_fill(ui->bar, 0, 0, 1, MICWORD_BAR_H);

  micword_make_text(scr, &ui->gate, "SERIAL PRINTS YES / NO",
                    LV_ALIGN_BOTTOM_MID, 0, -38, 360, false);
  return OK;
}

static void micword_update_bar(FAR struct micword_ui_s *ui, uint32_t value)
{
  uint32_t width;

  width = (value * (MICWORD_BAR_W - 8)) / 100;
  if (width < 1)
    {
      width = 1;
    }
  else if (width > MICWORD_BAR_W - 8)
    {
      width = MICWORD_BAR_W - 8;
    }

  lv_obj_set_pos(ui->bar_fill, 4, 4);
  lv_obj_set_size(ui->bar_fill, width, MICWORD_BAR_H - 8);
}

static void micword_update_ui(FAR struct micword_ui_s *ui,
                              FAR const struct micword_audio_s *audio,
                              FAR const struct micword_result_s *result)
{
  char line[96];
  uint32_t level;
  FAR const char *state;

  if (!audio->ready)
    {
      micword_text_set(&ui->state, "MIC ERROR");
      snprintf(line, sizeof(line), "PCM_IN0 ERROR %d", audio->error);
      micword_text_set(&ui->gate, line);
      micword_text_set(&ui->word, "ERR");
      micword_update_bar(ui, 0);
      return;
    }

  switch (audio->gate)
    {
      default:
      case MICWORD_GATE_IDLE:
        state = "LISTEN";
        break;

      case MICWORD_GATE_CAPTURING:
        state = "CAPTURE";
        break;

      case MICWORD_GATE_READY:
        state = "READY";
        break;

      case MICWORD_GATE_RUNNING:
        state = "RUNNING";
        break;
    }

  snprintf(line, sizeof(line), "%s", state);
  micword_text_set(&ui->state, line);

  if (audio->gate == MICWORD_GATE_CAPTURING)
    {
      micword_text_set(&ui->word, "LISTEN");
    }
  else if (audio->gate == MICWORD_GATE_RUNNING)
    {
      micword_text_set(&ui->word, "RUN");
    }
  else if (result->valid && result->heard_word)
    {
      micword_text_set(&ui->word, result->label);
    }
  else
    {
      micword_text_set(&ui->word, "LISTEN");
    }

  if (result->valid && result->heard_word)
    {
      snprintf(line, sizeof(line), "YES %02d%%  NO %02d%%  UNK %02d%%",
               (int)(result->scores[2] * 100.0f + 0.5f),
               (int)(result->scores[3] * 100.0f + 0.5f),
               (int)(result->scores[1] * 100.0f + 0.5f));
      micword_text_set(&ui->score, line);
    }
  else
    {
      micword_text_set(&ui->score, "SAY YES OR NO");
    }

  snprintf(line, sizeof(line), "SERIAL PRINTS YES / NO");
  micword_text_set(&ui->gate, line);

  if (audio->gate == MICWORD_GATE_CAPTURING)
    {
      level = 65;
    }
  else if (audio->gate == MICWORD_GATE_RUNNING)
    {
      level = 90;
    }
  else if (result->valid && result->heard_word)
    {
      level = (uint32_t)(result->scores[result->index] * 100.0f + 0.5f);
      if (level > 100)
        {
          level = 100;
        }
    }
  else
    {
      level = 0;
    }

  micword_update_bar(ui, level);
}

static int micword_lvgl_start(FAR lv_nuttx_result_t *result)
{
  lv_nuttx_dsc_t info;

  memset(result, 0, sizeof(*result));

  if (lv_is_initialized())
    {
      printf("micword: LVGL is already initialized\n");
      return -EBUSY;
    }

  lv_init();
  lv_nuttx_dsc_init(&info);
  info.fb_path = MICWORD_LCD_PATH;
  info.input_path = NULL;
  info.utouch_path = NULL;

  lv_nuttx_init(&info, result);
  if (result->disp == NULL)
    {
      printf("micword: lv_nuttx_init failed for %s\n", MICWORD_LCD_PATH);
      lv_deinit();
      return -ENODEV;
    }

  return OK;
}

static void micword_lvgl_stop(FAR lv_nuttx_result_t *result)
{
  lv_nuttx_deinit(result);
  lv_deinit();
}

/****************************************************************************
 * Public Functions
 ****************************************************************************/

extern "C" int main(int argc, FAR char *argv[])
{
  lv_nuttx_result_t lv_result;
  struct micword_audio_s audio;
  struct micword_result_s latest_result;
  struct micword_result_s word_result;
  struct micword_ui_s ui;
  FAR const tflite::Model *model;
  tflite::MicroMutableOpResolver<4> resolver;
  uint32_t start_ms;
  uint32_t last_detect_ms;
  int last_detect_index;
  int pending_detect_index;
  int pending_detect_count;
  int duration;
  int ret;
  bool debug;
  bool detect_armed;

  duration = micword_duration(argc, argv);
  if (duration < 0)
    {
      return EXIT_FAILURE;
    }

  debug = micword_debug_enabled(argc, argv);
  model = tflite::GetModel(g_micword_model);
  memset(&latest_result, 0, sizeof(latest_result));
  memset(&word_result, 0, sizeof(word_result));
  word_result.schema_version = model->version();
  if (word_result.schema_version != TFLITE_SCHEMA_VERSION)
    {
      printf("micword: schema %d != runtime %d\n",
             word_result.schema_version, TFLITE_SCHEMA_VERSION);
      return EXIT_FAILURE;
    }

  if (resolver.AddDepthwiseConv2D() != kTfLiteOk ||
      resolver.AddFullyConnected() != kTfLiteOk ||
      resolver.AddSoftmax() != kTfLiteOk ||
      resolver.AddReshape() != kTfLiteOk)
    {
      printf("micword: resolver setup failed\n");
      return EXIT_FAILURE;
    }

  memset(g_micword_tensor_arena, 0, sizeof(g_micword_tensor_arena));
  tflite::MicroInterpreter interpreter(model, resolver,
                                       g_micword_tensor_arena,
                                       MICWORD_TENSOR_ARENA);

  ret = micword_model_init(&interpreter, &word_result);
  if (ret < 0)
    {
      return EXIT_FAILURE;
    }

  ret = micword_lvgl_start(&lv_result);
  if (ret < 0)
    {
      return EXIT_FAILURE;
    }

  ret = micword_create_ui(&ui);
  if (ret < 0)
    {
      micword_lvgl_stop(&lv_result);
      return EXIT_FAILURE;
    }

  ret = micword_audio_start(&audio);
  if (ret < 0)
    {
      printf("micword: audio start failed for %s: %d\n",
             MICWORD_AUDIO_PATH, audio.error);
    }

  printf("micword: listening on %s, drawing on %s for %d seconds\n",
         MICWORD_AUDIO_PATH, MICWORD_LCD_PATH, duration);
  printf("micword: runs one 1-second speech window every %u ms\n",
         (unsigned int)MICWORD_INFER_INTERVAL_MS);
  printf("micword: serial prints only HEARD YES / HEARD NO detections\n");
  if (debug)
    {
      printf("micword: debug score logging enabled\n");
    }
  printf("\n=== MICWORD AUTO MICRO SPEECH ACTIVE ===\n");

  start_ms = micword_millis();
  last_detect_ms = 0;
  last_detect_index = -1;
  pending_detect_index = -1;
  pending_detect_count = 0;
  detect_armed = true;
  micword_update_ui(&ui, &audio, &word_result);
  lv_refr_now(lv_result.disp);

  while (duration == 0 ||
         micword_millis() - start_ms < (uint32_t)duration * 1000)
    {
      uint32_t now_ms;

      micword_audio_poll(&audio);
      now_ms = micword_millis();

      if (audio.ready &&
          audio.rolling_filled >= MICWORD_CAPTURE_SAMPLES &&
          now_ms >= audio.ignore_until_ms &&
          now_ms - audio.last_inference_ms >= MICWORD_INFER_INTERVAL_MS)
        {
          struct micword_energy_s window_energy;
          uint32_t model_gain;
          bool suppressed;

          audio.last_inference_ms = now_ms;
          micword_copy_rolling_audio(&audio, g_micword_infer_audio);
          micword_measure_energy(g_micword_infer_audio,
                                 MICWORD_CAPTURE_SAMPLES,
                                 &window_energy);
          model_gain = micword_model_gain(&window_energy);
          ret = micword_run_inference(&interpreter, g_micword_infer_audio,
                                      model_gain, &latest_result);

          if (ret < 0)
            {
              memset(&latest_result, 0, sizeof(latest_result));
              pending_detect_index = -1;
              pending_detect_count = 0;
            }
          else
            {
              bool energy_ok = micword_has_detection_energy(&window_energy);

              if (debug)
                {
                  printf("micword: scores top=%s yes=%d%% no=%d%% "
                         "unknown=%d%% silence=%d%% "
                         "gain=%lu win_avg=%lu win_peak=%lu "
                         "buf_avg=%lu buf_peak=%lu ch=%d "
                         "chavg=%lu,%lu,%lu,%lu "
                         "chpeak=%lu,%lu,%lu,%lu\n",
                         latest_result.label,
                         (int)(latest_result.scores[2] * 100.0f + 0.5f),
                         (int)(latest_result.scores[3] * 100.0f + 0.5f),
                         (int)(latest_result.scores[1] * 100.0f + 0.5f),
                         (int)(latest_result.scores[0] * 100.0f + 0.5f),
                         (unsigned long)model_gain,
                         (unsigned long)window_energy.average_abs,
                         (unsigned long)window_energy.peak_abs,
                         (unsigned long)audio.stats.average_abs,
                         (unsigned long)audio.stats.peak_abs,
                         audio.stats.active_channel,
                         (unsigned long)audio.stats.channel_average[0],
                         (unsigned long)audio.stats.channel_average[1],
                         (unsigned long)audio.stats.channel_average[2],
                         (unsigned long)audio.stats.channel_average[3],
                         (unsigned long)audio.stats.channel_peak[0],
                         (unsigned long)audio.stats.channel_peak[1],
                         (unsigned long)audio.stats.channel_peak[2],
                         (unsigned long)audio.stats.channel_peak[3]);
                }

              if (!energy_ok)
                {
                  if (debug && latest_result.heard_word)
                    {
                      printf("micword: ignored %s low energy "
                             "avg=%lu/%u peak=%lu/%u\n",
                             micword_word_upper(latest_result.index),
                             (unsigned long)window_energy.average_abs,
                             (unsigned int)MICWORD_DETECT_MIN_AVG,
                             (unsigned long)window_energy.peak_abs,
                             (unsigned int)MICWORD_DETECT_MIN_PEAK);
                    }

                  detect_armed = true;
                  pending_detect_index = -1;
                  pending_detect_count = 0;
                }
              else if (!detect_armed)
                {
                  if (debug && latest_result.heard_word)
                    {
                      printf("micword: ignored %s waiting for quiet re-arm\n",
                             micword_word_upper(latest_result.index));
                    }

                  pending_detect_index = -1;
                  pending_detect_count = 0;
                }
              else if (latest_result.heard_word)
                {
                  bool fast_score =
                    latest_result.scores[latest_result.index] >=
                    MICWORD_DETECT_FAST_SCORE;

                  if (latest_result.index == pending_detect_index)
                    {
                      pending_detect_count++;
                    }
                  else
                    {
                      pending_detect_index = latest_result.index;
                      pending_detect_count = 1;
                    }

                  if (debug && !fast_score &&
                      pending_detect_count < MICWORD_DETECT_CONFIRM)
                    {
                      printf("micword: pending %s confirm=%d/%d\n",
                             micword_word_upper(latest_result.index),
                             pending_detect_count, MICWORD_DETECT_CONFIRM);
                    }

                  suppressed =
                    last_detect_index >= 0 &&
                    now_ms - last_detect_ms < MICWORD_DETECT_SUPPRESS_MS;

                  if (!suppressed &&
                      (fast_score ||
                       pending_detect_count >= MICWORD_DETECT_CONFIRM))
                    {
                      word_result = latest_result;
                      last_detect_ms = now_ms;
                      last_detect_index = latest_result.index;
                      detect_armed = false;
                      pending_detect_index = -1;
                      pending_detect_count = 0;

                      printf("micword: HEARD %s score=%d%% "
                             "yes=%d%% no=%d%% unknown=%d%% silence=%d%% "
                             "avg=%lu peak=%lu\n",
                             micword_word_upper(latest_result.index),
                             (int)(latest_result.scores[latest_result.index] *
                                   100.0f + 0.5f),
                             (int)(latest_result.scores[2] * 100.0f + 0.5f),
                             (int)(latest_result.scores[3] * 100.0f + 0.5f),
                             (int)(latest_result.scores[1] * 100.0f + 0.5f),
                             (int)(latest_result.scores[0] * 100.0f + 0.5f),
                             (unsigned long)window_energy.average_abs,
                             (unsigned long)window_energy.peak_abs);

                      micword_update_ui(&ui, &audio, &word_result);
                      lv_refr_now(lv_result.disp);
                    }
                  else if (debug && suppressed)
                    {
                      printf("micword: ignored %s cooldown %lums/%ums\n",
                             micword_word_upper(latest_result.index),
                             (unsigned long)(now_ms - last_detect_ms),
                             (unsigned int)MICWORD_DETECT_SUPPRESS_MS);
                    }
                }
              else
                {
                  pending_detect_index = -1;
                  pending_detect_count = 0;
                }
            }
        }

      lv_timer_handler();
      usleep(MICWORD_TICK_MS * 1000);
    }

  lv_refr_now(lv_result.disp);
  printf("micword: buffers=%lu triggers=%lu last_avg=%lu last_peak=%lu\n",
         (unsigned long)audio.stats.buffers_seen,
         (unsigned long)audio.stats.triggers_seen,
         (unsigned long)audio.stats.average_abs,
         (unsigned long)audio.stats.peak_abs);
  printf("micword: done\n");

  micword_audio_stop(&audio);
  micword_lvgl_stop(&lv_result);
  return EXIT_SUCCESS;
}
