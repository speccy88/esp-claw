/****************************************************************************
 * apps/examples/rlcdlvgl/rlcdlvgl_main.c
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

/****************************************************************************
 * Pre-processor Definitions
 ****************************************************************************/

#define RLCDLVGL_LCD_PATH         "/dev/lcd0"
#define RLCDLVGL_AUDIO_PATH       "/dev/audio/pcm_in0"
#define RLCDLVGL_DEFAULT_SECONDS  600
#define RLCDLVGL_TICK_MS         50
#define RLCDLVGL_UPDATE_MS       750
#define RLCDLVGL_SAMPLE_RATE     16000
#define RLCDLVGL_AUDIO_CHANNELS  4
#define RLCDLVGL_AUDIO_BITS      16
#define RLCDLVGL_SCOPE_BARS      48
#define RLCDLVGL_SCOPE_W         360
#define RLCDLVGL_SCOPE_H         136
#define RLCDLVGL_SCOPE_BAR_W     5
#define RLCDLVGL_SCOPE_BAR_STEP  7
#define RLCDLVGL_SCOPE_BAR_X0    10
#define RLCDLVGL_SCOPE_BAR_BASE  124
#define RLCDLVGL_SCOPE_BAR_MAX   112
#define RLCDLVGL_AUDIO_POLL_MAX  4
#define RLCDLVGL_PEAK_DISPLAY_FS 4096
#define RLCDLVGL_AVG_DISPLAY_FS  2048

#if LV_FONT_UNSCII_16
#  define RLCDLVGL_TEXT_FONT     (&lv_font_unscii_16)
#else
#  define RLCDLVGL_TEXT_FONT     LV_FONT_DEFAULT
#endif

#define RLCDLVGL_TITLE_FONT      RLCDLVGL_TEXT_FONT

/****************************************************************************
 * Private Types
 ****************************************************************************/

struct rlcdlvgl_audio_stats_s
{
  uint8_t peak_percent;
  uint8_t average_percent;
  uint16_t peak_raw;
  uint32_t buffers_seen;
};

struct rlcdlvgl_audio_s
{
  int fd;
  mqd_t mq;
  char mqname[16];
  FAR struct ap_buffer_s **buffers;
  struct ap_buffer_info_s buffer_info;
  struct rlcdlvgl_audio_stats_s stats;
  bool ready;
  bool started;
  bool queued;
  bool complete;
  int error;
};

struct rlcdlvgl_ui_s
{
  FAR lv_obj_t *scope;
  FAR lv_obj_t *bars[RLCDLVGL_SCOPE_BARS];
  FAR lv_obj_t *bar;
  FAR lv_obj_t *status_label;
  FAR lv_obj_t *meter_label;
  uint8_t history[RLCDLVGL_SCOPE_BARS];
};

/****************************************************************************
 * Private Functions
 ****************************************************************************/

static void rlcdlvgl_style_screen(FAR lv_obj_t *scr)
{
  lv_obj_set_style_bg_color(scr, lv_color_white(), 0);
  lv_obj_set_style_bg_opa(scr, LV_OPA_COVER, 0);
  lv_obj_set_style_pad_all(scr, 0, 0);
}

static FAR lv_obj_t *rlcdlvgl_make_label(FAR lv_obj_t *parent,
                                         FAR const char *text,
                                         lv_align_t align, int32_t x,
                                         int32_t y,
                                         FAR const lv_font_t *font,
                                         int32_t width)
{
  FAR lv_obj_t *label = lv_label_create(parent);

  lv_label_set_text(label, text);
  lv_obj_set_style_text_color(label, lv_color_black(), 0);
  lv_obj_set_style_text_font(label, font, 0);
  lv_obj_set_style_bg_color(label, lv_color_white(), 0);
  lv_obj_set_style_bg_opa(label, LV_OPA_COVER, 0);

  if (width > 0)
    {
      lv_obj_set_width(label, width);
      lv_label_set_long_mode(label, LV_LABEL_LONG_CLIP);
      lv_obj_set_style_text_align(label, LV_TEXT_ALIGN_CENTER, 0);
    }

  lv_obj_align(label, align, x, y);

  return label;
}

static FAR lv_obj_t *rlcdlvgl_make_bar(FAR lv_obj_t *parent)
{
  FAR lv_obj_t *bar = lv_bar_create(parent);

  lv_obj_set_size(bar, 352, 26);
  lv_obj_align(bar, LV_ALIGN_BOTTOM_MID, 0, -34);
  lv_bar_set_range(bar, 0, 100);
  lv_bar_set_value(bar, 0, LV_ANIM_OFF);
  lv_obj_set_style_bg_color(bar, lv_color_white(), LV_PART_MAIN);
  lv_obj_set_style_bg_opa(bar, LV_OPA_COVER, LV_PART_MAIN);
  lv_obj_set_style_border_color(bar, lv_color_black(), LV_PART_MAIN);
  lv_obj_set_style_border_width(bar, 2, LV_PART_MAIN);
  lv_obj_set_style_radius(bar, 0, LV_PART_MAIN);
  lv_obj_set_style_bg_color(bar, lv_color_black(), LV_PART_INDICATOR);
  lv_obj_set_style_bg_opa(bar, LV_OPA_COVER, LV_PART_INDICATOR);
  lv_obj_set_style_radius(bar, 0, LV_PART_INDICATOR);

  return bar;
}

static uint32_t rlcdlvgl_millis(void)
{
  struct timespec ts;

  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint32_t)(ts.tv_sec * 1000 + ts.tv_nsec / 1000000);
}

static int rlcdlvgl_duration(int argc, FAR char *argv[])
{
  long seconds;
  FAR char *endptr;

  if (argc < 2)
    {
      return RLCDLVGL_DEFAULT_SECONDS;
    }

  seconds = strtol(argv[1], &endptr, 10);
  if (*endptr != '\0' || seconds < 0)
    {
      printf("usage: %s [seconds]\n", argv[0]);
      printf("       seconds=0 keeps the proof screen running\n");
      return -1;
    }

  return (int)seconds;
}

static int16_t rlcdlvgl_get_s16le(FAR const uint8_t *sample)
{
  uint16_t value;

  value = (uint16_t)sample[0] | ((uint16_t)sample[1] << 8);
  return (int16_t)value;
}

static void rlcdlvgl_measure_audio(FAR struct rlcdlvgl_audio_s *audio,
                                   FAR const struct ap_buffer_s *apb)
{
  FAR const uint8_t *samples;
  uint32_t sample_count;
  uint64_t total_abs;
  uint32_t display_average;
  uint32_t display_peak;
  uint32_t peak;
  uint32_t i;

  if (apb == NULL || apb->samp == NULL || apb->nbytes < 2)
    {
      return;
    }

  samples = apb->samp;
  sample_count = apb->nbytes / 2;
  total_abs = 0;
  peak = 0;

  for (i = 0; i < sample_count; i++)
    {
      int32_t sample = rlcdlvgl_get_s16le(&samples[i * 2]);
      uint32_t magnitude = sample < 0 ? (uint32_t)-sample : (uint32_t)sample;

      if (magnitude > peak)
        {
          peak = magnitude;
        }

      total_abs += magnitude;
    }

  if (peak > 32768)
    {
      peak = 32768;
    }

  display_peak = (peak * 100) / RLCDLVGL_PEAK_DISPLAY_FS;
  display_average =
    ((total_abs / sample_count) * 100) / RLCDLVGL_AVG_DISPLAY_FS;

  if (display_peak > 100)
    {
      display_peak = 100;
    }

  if (display_average > 100)
    {
      display_average = 100;
    }

  audio->stats.peak_raw = peak;
  audio->stats.peak_percent = display_peak;
  audio->stats.average_percent = display_average;
  audio->stats.buffers_seen++;
}

static int rlcdlvgl_audio_enqueue(FAR struct rlcdlvgl_audio_s *audio,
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

static int rlcdlvgl_audio_alloc_buffers(FAR struct rlcdlvgl_audio_s *audio)
{
  struct audio_buf_desc_s desc;
  int ret;
  int i;

  audio->buffers = calloc(audio->buffer_info.nbuffers,
                          sizeof(FAR struct ap_buffer_s *));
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

static void rlcdlvgl_audio_free_buffers(FAR struct rlcdlvgl_audio_s *audio)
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

static int rlcdlvgl_audio_start(FAR struct rlcdlvgl_audio_s *audio)
{
  struct audio_caps_desc_s cap_desc;
  struct mq_attr attr;
  int ret;
  int i;

  memset(audio, 0, sizeof(*audio));
  audio->fd = -1;
  audio->mq = (mqd_t)-1;
  snprintf(audio->mqname, sizeof(audio->mqname), "/rlcd%ld",
           (long)getpid());

  audio->fd = open(RLCDLVGL_AUDIO_PATH, O_RDONLY);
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
  cap_desc.caps.ac_channels = RLCDLVGL_AUDIO_CHANNELS;
  cap_desc.caps.ac_controls.hw[0] = RLCDLVGL_SAMPLE_RATE;
  cap_desc.caps.ac_controls.b[2] = RLCDLVGL_AUDIO_BITS;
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

  ret = rlcdlvgl_audio_alloc_buffers(audio);
  if (ret < 0)
    {
      return ret;
    }

  for (i = 0; i < audio->buffer_info.nbuffers; i++)
    {
      ret = rlcdlvgl_audio_enqueue(audio, audio->buffers[i]);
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
  return OK;
}

static void rlcdlvgl_audio_stop(FAR struct rlcdlvgl_audio_s *audio)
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

  rlcdlvgl_audio_free_buffers(audio);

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

static int rlcdlvgl_audio_poll(FAR struct rlcdlvgl_audio_s *audio)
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

  for (; received < RLCDLVGL_AUDIO_POLL_MAX; received++)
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

                rlcdlvgl_measure_audio(audio, apb);
                updates++;

                if (audio->started)
                  {
                    rlcdlvgl_audio_enqueue(audio, apb);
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

static FAR lv_obj_t *rlcdlvgl_make_scope(FAR lv_obj_t *parent,
                                         FAR struct rlcdlvgl_ui_s *ui)
{
  FAR lv_obj_t *scope;
  FAR lv_obj_t *baseline;
  int i;

  scope = lv_obj_create(parent);
  lv_obj_set_size(scope, RLCDLVGL_SCOPE_W, RLCDLVGL_SCOPE_H);
  lv_obj_align(scope, LV_ALIGN_TOP_MID, 0, 62);
  lv_obj_clear_flag(scope, LV_OBJ_FLAG_SCROLLABLE);
  lv_obj_set_style_bg_color(scope, lv_color_white(), 0);
  lv_obj_set_style_bg_opa(scope, LV_OPA_COVER, 0);
  lv_obj_set_style_border_color(scope, lv_color_black(), 0);
  lv_obj_set_style_border_width(scope, 3, 0);
  lv_obj_set_style_radius(scope, 0, 0);
  lv_obj_set_style_pad_all(scope, 0, 0);

  baseline = lv_obj_create(scope);
  lv_obj_set_size(baseline, RLCDLVGL_SCOPE_W - 20, 3);
  lv_obj_set_pos(baseline, 10, RLCDLVGL_SCOPE_BAR_BASE);
  lv_obj_clear_flag(baseline, LV_OBJ_FLAG_SCROLLABLE);
  lv_obj_set_style_bg_color(baseline, lv_color_black(), 0);
  lv_obj_set_style_bg_opa(baseline, LV_OPA_COVER, 0);
  lv_obj_set_style_border_width(baseline, 0, 0);
  lv_obj_set_style_radius(baseline, 0, 0);
  lv_obj_set_style_pad_all(baseline, 0, 0);

  for (i = 0; i < RLCDLVGL_SCOPE_BARS; i++)
    {
      ui->bars[i] = lv_obj_create(scope);
      lv_obj_set_size(ui->bars[i], RLCDLVGL_SCOPE_BAR_W, 2);
      lv_obj_set_pos(ui->bars[i],
                     RLCDLVGL_SCOPE_BAR_X0 + i * RLCDLVGL_SCOPE_BAR_STEP,
                     RLCDLVGL_SCOPE_BAR_BASE - 2);
      lv_obj_clear_flag(ui->bars[i], LV_OBJ_FLAG_SCROLLABLE);
      lv_obj_set_style_bg_color(ui->bars[i], lv_color_black(), 0);
      lv_obj_set_style_bg_opa(ui->bars[i], LV_OPA_COVER, 0);
      lv_obj_set_style_border_width(ui->bars[i], 0, 0);
      lv_obj_set_style_radius(ui->bars[i], 0, 0);
      lv_obj_set_style_pad_all(ui->bars[i], 0, 0);
      ui->history[i] = 0;
    }

  return scope;
}

static void rlcdlvgl_scope_push(FAR struct rlcdlvgl_ui_s *ui,
                                uint8_t value)
{
  int i;

  for (i = 0; i < RLCDLVGL_SCOPE_BARS - 1; i++)
    {
      ui->history[i] = ui->history[i + 1];
    }

  ui->history[RLCDLVGL_SCOPE_BARS - 1] = value;

  for (i = 0; i < RLCDLVGL_SCOPE_BARS; i++)
    {
      uint16_t height =
        (ui->history[i] * RLCDLVGL_SCOPE_BAR_MAX + 99) / 100;

      if (height < 2)
        {
          height = 2;
        }
      else if (height > RLCDLVGL_SCOPE_BAR_MAX)
        {
          height = RLCDLVGL_SCOPE_BAR_MAX;
        }

      lv_obj_set_size(ui->bars[i], RLCDLVGL_SCOPE_BAR_W, height);
      lv_obj_set_pos(ui->bars[i],
                     RLCDLVGL_SCOPE_BAR_X0 + i * RLCDLVGL_SCOPE_BAR_STEP,
                     RLCDLVGL_SCOPE_BAR_BASE - height);
    }
}

static void rlcdlvgl_update_ui(FAR struct rlcdlvgl_ui_s *ui,
                               FAR const struct rlcdlvgl_audio_s *audio,
                               uint32_t frame)
{
  char text[80];
  uint8_t peak;

  if (audio->ready)
    {
      peak = audio->stats.peak_percent;

      rlcdlvgl_scope_push(ui, peak);
      lv_bar_set_value(ui->bar, peak, LV_ANIM_OFF);
      snprintf(text, sizeof(text), "PEAK %03u%%   AVG %03u%%",
               audio->stats.peak_percent, audio->stats.average_percent);
      lv_label_set_text(ui->meter_label, text);

      snprintf(text, sizeof(text), "MIC %dK %dCH   BUF %06lu",
               RLCDLVGL_SAMPLE_RATE / 1000, RLCDLVGL_AUDIO_CHANNELS,
               (unsigned long)audio->stats.buffers_seen);
      lv_label_set_text(ui->status_label, text);
    }
  else
    {
      rlcdlvgl_scope_push(ui, 0);
      lv_bar_set_value(ui->bar, 0, LV_ANIM_OFF);
      snprintf(text, sizeof(text), "MIC ERROR %03d", audio->error);
      lv_label_set_text(ui->meter_label, text);
      snprintf(text, sizeof(text), "WAITING PCM_IN0  FRAME %04lu",
               (unsigned long)frame);
      lv_label_set_text(ui->status_label, text);
    }
}

static int rlcdlvgl_create_ui(FAR struct rlcdlvgl_ui_s *ui)
{
  FAR lv_obj_t *scr = lv_screen_active();

  if (scr == NULL)
    {
      return -1;
    }

  rlcdlvgl_style_screen(scr);

  rlcdlvgl_make_label(scr, "MIC SCOPE", LV_ALIGN_TOP_MID, 0, 8,
                      RLCDLVGL_TITLE_FONT, 360);
  rlcdlvgl_make_label(scr, "NUTTX LVGL ES7210", LV_ALIGN_TOP_MID, 0, 32,
                      RLCDLVGL_TEXT_FONT, 360);

  ui->scope = rlcdlvgl_make_scope(scr, ui);
  if (ui->scope == NULL)
    {
      return -1;
    }

  ui->meter_label = rlcdlvgl_make_label(scr, "PEAK 000%   AVG 000%",
                                        LV_ALIGN_BOTTOM_MID, 0, -76,
                                        RLCDLVGL_TEXT_FONT, 360);
  ui->bar = rlcdlvgl_make_bar(scr);
  ui->status_label = rlcdlvgl_make_label(scr, "STARTING PCM_IN0",
                                         LV_ALIGN_BOTTOM_MID, 0, -6,
                                         RLCDLVGL_TEXT_FONT, 360);

  return 0;
}

/****************************************************************************
 * Public Functions
 ****************************************************************************/

int main(int argc, FAR char *argv[])
{
  lv_nuttx_dsc_t info;
  lv_nuttx_result_t result;
  struct rlcdlvgl_audio_s audio;
  struct rlcdlvgl_ui_s ui;
  uint32_t frame;
  uint32_t start_ms;
  uint32_t now_ms;
  uint32_t last_update_ms;
  int duration;
  int ret;

  duration = rlcdlvgl_duration(argc, argv);
  if (duration < 0)
    {
      return EXIT_FAILURE;
    }

  if (lv_is_initialized())
    {
      printf("rlcdlvgl: LVGL is already initialized\n");
      return EXIT_FAILURE;
    }

  lv_init();
  lv_nuttx_dsc_init(&info);
  info.fb_path = RLCDLVGL_LCD_PATH;
  info.input_path = NULL;
  info.utouch_path = NULL;

  lv_nuttx_init(&info, &result);
  if (result.disp == NULL)
    {
      printf("rlcdlvgl: lv_nuttx_init failed for %s\n", RLCDLVGL_LCD_PATH);
      lv_deinit();
      return EXIT_FAILURE;
    }

  memset(&ui, 0, sizeof(ui));
  if (rlcdlvgl_create_ui(&ui) < 0)
    {
      printf("rlcdlvgl: failed to create LVGL widgets\n");
      lv_nuttx_deinit(&result);
      lv_deinit();
      return EXIT_FAILURE;
    }

  ret = rlcdlvgl_audio_start(&audio);
  if (ret < 0)
    {
      printf("rlcdlvgl: audio start failed for %s: %d\n",
             RLCDLVGL_AUDIO_PATH, audio.error);
    }

  printf("rlcdlvgl: drawing microphone scope on %s from %s for %d seconds\n",
         RLCDLVGL_LCD_PATH, RLCDLVGL_AUDIO_PATH, duration);
  printf("\n=== RLCD LVGL MICROPHONE SCOPE ACTIVE ===\n");

  start_ms = rlcdlvgl_millis();
  last_update_ms = start_ms;
  frame = 0;
  rlcdlvgl_update_ui(&ui, &audio, frame);

  while (duration == 0 ||
         rlcdlvgl_millis() - start_ms < (uint32_t)duration * 1000)
    {
      rlcdlvgl_audio_poll(&audio);
      now_ms = rlcdlvgl_millis();

      if (now_ms - last_update_ms >= RLCDLVGL_UPDATE_MS)
        {
          rlcdlvgl_update_ui(&ui, &audio, frame);
          last_update_ms = now_ms;
          frame++;
        }

      lv_timer_handler();
      usleep(RLCDLVGL_TICK_MS * 1000);
    }

  lv_refr_now(result.disp);
  printf("rlcdlvgl: captured %lu audio buffers, last peak %u%%\n",
         (unsigned long)audio.stats.buffers_seen,
         audio.stats.peak_percent);
  printf("rlcdlvgl: done\n");

  rlcdlvgl_audio_stop(&audio);
  lv_nuttx_deinit(&result);
  lv_deinit();
  return EXIT_SUCCESS;
}
