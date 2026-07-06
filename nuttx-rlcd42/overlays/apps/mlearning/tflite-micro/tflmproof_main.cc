/****************************************************************************
 * apps/mlearning/tflite-micro/tflmproof_main.cc
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 ****************************************************************************/

/****************************************************************************
 * Included Files
 ****************************************************************************/

#include <nuttx/config.h>

#include <errno.h>
#include <inttypes.h>
#include <malloc.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <lvgl/lvgl.h>

#include <esp_nn.h>

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "examples/hello_world/main/model.h"

/****************************************************************************
 * External Data
 ****************************************************************************/

extern long long fc_esp_nn_total_calls;

/****************************************************************************
 * Pre-processor Definitions
 ****************************************************************************/

#define TFLMPROOF_LCD_PATH         "/dev/lcd0"
#define TFLMPROOF_DEFAULT_SECONDS  30
#define TFLMPROOF_TICK_MS          50
#define TFLMPROOF_TENSOR_ARENA     65536
#define TFLMPROOF_ARENA_ALIGN      16
#define TFLMPROOF_RESULTS          5
#define TFLMPROOF_VEC_SIZE         32
#define TFLMPROOF_PI               3.14159265359f
#define TFLMPROOF_X_RANGE          (2.0f * TFLMPROOF_PI)

#if LV_FONT_UNSCII_16
#  define TFLMPROOF_TEXT_FONT      (&lv_font_unscii_16)
#else
#  define TFLMPROOF_TEXT_FONT      LV_FONT_DEFAULT
#endif

/****************************************************************************
 * Private Types
 ****************************************************************************/

struct tflmproof_result_s
{
  float x;
  float y;
  int8_t x_quantized;
  int8_t y_quantized;
};

struct tflmproof_state_s
{
  struct tflmproof_result_s results[TFLMPROOF_RESULTS];
  char status[96];
  int schema_version;
  int invoke_count;
  int model_bytes;
  int arena_bytes;
  int input_zero;
  int output_zero;
  int esp_nn_calls;
  int vec_size;
  int vec_mismatches;
  float input_scale;
  float output_scale;
  FAR void *arena;
  bool vec_passed;
  bool passed;
};

/****************************************************************************
 * Private Data
 ****************************************************************************/

static const float g_tflmproof_x_values[TFLMPROOF_RESULTS] =
{
  0.0f,
  TFLMPROOF_PI * 0.5f,
  TFLMPROOF_PI,
  TFLMPROOF_PI * 1.5f,
  TFLMPROOF_X_RANGE,
};

alignas(TFLMPROOF_ARENA_ALIGN)
static uint8_t g_tflmproof_tensor_arena[TFLMPROOF_TENSOR_ARENA];

/****************************************************************************
 * Private Functions
 ****************************************************************************/

static uint32_t tflmproof_millis(void)
{
  struct timespec ts;

  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint32_t)(ts.tv_sec * 1000 + ts.tv_nsec / 1000000);
}

static void tflmproof_write(FAR const char *text)
{
  write(STDOUT_FILENO, text, strlen(text));
}

static void tflmproof_log(FAR const char *fmt, ...)
{
  char line[192];
  va_list ap;
  int len;

  va_start(ap, fmt);
  len = vsnprintf(line, sizeof(line), fmt, ap);
  va_end(ap);

  if (len < 0)
    {
      return;
    }

  if (len >= (int)sizeof(line))
    {
      len = sizeof(line) - 1;
      line[len] = '\0';
    }

  tflmproof_write(line);
}

static float tflmproof_abs(float value)
{
  return value < 0.0f ? -value : value;
}

static int8_t tflmproof_quantize(float value, float scale, int zero_point)
{
  float scaled;
  int32_t quantized;

  if (scale == 0.0f)
    {
      return (int8_t)zero_point;
    }

  scaled = value / scale + (float)zero_point;
  quantized = (int32_t)(scaled + (scaled >= 0.0f ? 0.5f : -0.5f));

  if (quantized > 127)
    {
      quantized = 127;
    }
  else if (quantized < -128)
    {
      quantized = -128;
    }

  return (int8_t)quantized;
}

static int tflmproof_duration(int argc, FAR char *argv[])
{
  FAR char *endptr;
  long seconds;

  if (argc < 2)
    {
      return TFLMPROOF_DEFAULT_SECONDS;
    }

  seconds = strtol(argv[1], &endptr, 10);
  if (*endptr != '\0' || seconds < 0)
    {
      printf("usage: %s [seconds]\n", argv[0]);
      printf("       seconds=0 keeps the proof screen running\n");
      return -EINVAL;
    }

  return (int)seconds;
}

static bool tflmproof_results_look_like_sine(
  FAR const struct tflmproof_state_s *state)
{
  FAR const struct tflmproof_result_s *r = state->results;

  return r[1].y > 0.35f &&
         r[3].y < -0.35f &&
         tflmproof_abs(r[0].y) < 0.65f &&
         tflmproof_abs(r[2].y) < 0.70f &&
         (r[1].y - r[3].y) > 0.80f;
}

static void tflmproof_run_vec_smoke(FAR struct tflmproof_state_s *state)
{
  static const int8_t input1[TFLMPROOF_VEC_SIZE] =
  {
    -80, -72, -64, -56, -48, -40, -32, -24,
    -16,  -8,   0,   8,  16,  24,  32,  40,
     48,  56,  64,  72,  80,  88,  96, 104,
    112, 120, -12,  18, -27,  36, -45,  54
  };
  static const int8_t input2[TFLMPROOF_VEC_SIZE] =
  {
     12, -18,  24, -30,  36, -42,  48, -54,
     60, -66,  72, -78,  84, -90,  96, -102,
    108, -114, 120, -126,  10, -20,  30, -40,
     50,  -60, 70,  -80,  90, -100, 110, -120
  };
  int8_t ref[TFLMPROOF_VEC_SIZE];
  int8_t opt[TFLMPROOF_VEC_SIZE];
  int i;

  esp_nn_add_elementwise_s8_ansi(input1, input2,
                                 0, 0,
                                 1073741824, 1073741824,
                                 -1, -1, 0,
                                 ref, 0, 1073741824, -1,
                                 -128, 127,
                                 TFLMPROOF_VEC_SIZE);

  esp_nn_add_elementwise_s8(input1, input2,
                            0, 0,
                            1073741824, 1073741824,
                            -1, -1, 0,
                            opt, 0, 1073741824, -1,
                            -128, 127,
                            TFLMPROOF_VEC_SIZE);

  state->vec_size = TFLMPROOF_VEC_SIZE;
  state->vec_mismatches = 0;

  for (i = 0; i < TFLMPROOF_VEC_SIZE; i++)
    {
      if (ref[i] != opt[i])
        {
          state->vec_mismatches++;
        }
    }

  state->vec_passed = state->vec_mismatches == 0;
}

static int tflmproof_run_model(FAR struct tflmproof_state_s *state)
{
  FAR const tflite::Model *model;
  FAR TfLiteTensor *input;
  FAR TfLiteTensor *output;
  tflite::MicroMutableOpResolver<1> resolver;
  long long esp_nn_calls_before;
  int i;

  state->model_bytes = g_model_len;
  state->arena_bytes = TFLMPROOF_TENSOR_ARENA;
  state->arena = g_tflmproof_tensor_arena;

  tflmproof_log("tflmproof: mapping embedded model\n");
  model = tflite::GetModel(g_model);
  state->schema_version = model->version();
  if (state->schema_version != TFLITE_SCHEMA_VERSION)
    {
      snprintf(state->status, sizeof(state->status),
               "schema %d != runtime %d",
               state->schema_version, TFLITE_SCHEMA_VERSION);
      return -EINVAL;
    }

  tflmproof_log("tflmproof: adding FullyConnected resolver\n");
  if (resolver.AddFullyConnected() != kTfLiteOk)
    {
      snprintf(state->status, sizeof(state->status),
               "AddFullyConnected failed");
      return -EINVAL;
    }

  memset(g_tflmproof_tensor_arena, 0, sizeof(g_tflmproof_tensor_arena));
  tflmproof_log("tflmproof: creating interpreter\n");
  tflite::MicroInterpreter interpreter(model, resolver,
                                       g_tflmproof_tensor_arena,
                                       TFLMPROOF_TENSOR_ARENA);

  tflmproof_log("tflmproof: allocating tensors\n");
  if (interpreter.AllocateTensors() != kTfLiteOk)
    {
      snprintf(state->status, sizeof(state->status),
               "AllocateTensors failed");
      return -ENOMEM;
    }

  input = interpreter.input(0);
  output = interpreter.output(0);
  if (input == NULL || output == NULL)
    {
      snprintf(state->status, sizeof(state->status), "missing tensors");
      return -EINVAL;
    }

  if (input->type != kTfLiteInt8 || output->type != kTfLiteInt8)
    {
      snprintf(state->status, sizeof(state->status),
               "unexpected tensor type in=%d out=%d",
               input->type, output->type);
      return -EINVAL;
    }

  state->input_scale = input->params.scale;
  state->input_zero = input->params.zero_point;
  state->output_scale = output->params.scale;
  state->output_zero = output->params.zero_point;
  esp_nn_calls_before = fc_esp_nn_total_calls;

  for (i = 0; i < TFLMPROOF_RESULTS; i++)
    {
      int8_t x_quantized;
      int8_t y_quantized;
      float y;

      x_quantized = tflmproof_quantize(g_tflmproof_x_values[i],
                                       state->input_scale, state->input_zero);
      input->data.int8[0] = x_quantized;

      if (interpreter.Invoke() != kTfLiteOk)
        {
          snprintf(state->status, sizeof(state->status),
                   "Invoke failed at sample %d", i);
          return -EIO;
        }

      y_quantized = output->data.int8[0];
      y = ((float)y_quantized - (float)state->output_zero) *
          state->output_scale;

      state->results[i].x = g_tflmproof_x_values[i];
      state->results[i].y = y;
      state->results[i].x_quantized = x_quantized;
      state->results[i].y_quantized = y_quantized;
      state->invoke_count++;
    }

  state->esp_nn_calls = (int)(fc_esp_nn_total_calls - esp_nn_calls_before);
  state->passed = tflmproof_results_look_like_sine(state) &&
                  state->esp_nn_calls > 0 &&
                  state->vec_passed;
  snprintf(state->status, sizeof(state->status), "%s",
           state->passed ? "ESP-TFLM INT8 SINE PASS" : "SINE/ESP-NN CHECK FAIL");

  return state->passed ? OK : -ERANGE;
}

static void tflmproof_style_screen(FAR lv_obj_t *scr)
{
  lv_obj_clean(scr);
  lv_obj_set_style_bg_color(scr, lv_color_white(), 0);
  lv_obj_set_style_bg_opa(scr, LV_OPA_COVER, 0);
  lv_obj_set_style_pad_all(scr, 0, 0);
}

static FAR lv_obj_t *tflmproof_make_label(FAR lv_obj_t *parent,
                                          FAR const char *text,
                                          lv_align_t align,
                                          int32_t x, int32_t y,
                                          int32_t width,
                                          bool thick)
{
  FAR lv_obj_t *label = NULL;
  int copies = thick ? 2 : 1;
  int i;

  for (i = 0; i < copies; i++)
    {
      label = lv_label_create(parent);
      lv_label_set_text(label, text);
      lv_obj_set_style_text_color(label, lv_color_black(), 0);
      lv_obj_set_style_text_font(label, TFLMPROOF_TEXT_FONT, 0);
      lv_obj_set_style_bg_color(label, lv_color_white(), 0);
      lv_obj_set_style_bg_opa(label, LV_OPA_COVER, 0);
      lv_obj_set_style_text_letter_space(label, 0, 0);

      if (width > 0)
        {
          lv_obj_set_width(label, width);
          lv_label_set_long_mode(label, LV_LABEL_LONG_CLIP);
          lv_obj_set_style_text_align(label, LV_TEXT_ALIGN_CENTER, 0);
        }

      lv_obj_align(label, align, x + i, y);
    }

  return label;
}

static FAR lv_obj_t *tflmproof_make_box(FAR lv_obj_t *parent,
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

static void tflmproof_make_fill(FAR lv_obj_t *parent,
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
}

static void tflmproof_draw_bars(FAR lv_obj_t *scr,
                                FAR const struct tflmproof_state_s *state)
{
  FAR lv_obj_t *plot;
  char label[24];
  int baseline = 78;
  int i;

  plot = tflmproof_make_box(scr, 22, 80, 356, 118, 3);
  tflmproof_make_fill(plot, 12, baseline, 332, 3);

  for (i = 0; i < TFLMPROOF_RESULTS; i++)
    {
      float y = state->results[i].y;
      float magnitude;
      int height;
      int x;

      if (y > 1.0f)
        {
          y = 1.0f;
        }
      else if (y < -1.0f)
        {
          y = -1.0f;
        }

      magnitude = tflmproof_abs(y);
      height = 4 + (int)(magnitude * 54.0f);
      x = 26 + i * 64;

      if (y >= 0.0f)
        {
          tflmproof_make_fill(plot, x, baseline - height, 30, height);
        }
      else
        {
          tflmproof_make_fill(plot, x, baseline + 3, 30, height);
        }

      snprintf(label, sizeof(label), "%d", i);
      tflmproof_make_label(plot, label, LV_ALIGN_BOTTOM_LEFT,
                           x + 7, -4, 20, false);
    }
}

static int tflmproof_create_ui(FAR const struct tflmproof_state_s *state)
{
  FAR lv_obj_t *scr = lv_screen_active();
  char line[96];

  if (scr == NULL)
    {
      return -ENODEV;
    }

  tflmproof_style_screen(scr);

  tflmproof_make_label(scr, state->passed ? "TFLM PASS" : "TFLM FAIL",
                       LV_ALIGN_TOP_MID, 0, 8, 360, true);
  tflmproof_make_label(scr, "TFLITE + ESP-NN VEC", LV_ALIGN_TOP_MID,
                       0, 32, 360, false);

  snprintf(line, sizeof(line), "MODEL %dB  ARENA %dK",
           state->model_bytes, state->arena_bytes / 1024);
  tflmproof_make_label(scr, line, LV_ALIGN_TOP_MID, 0, 54, 360, false);

  tflmproof_draw_bars(scr, state);

  snprintf(line, sizeof(line), "SCHEMA %d/%d  INV %d  FC %d",
           state->schema_version, TFLITE_SCHEMA_VERSION,
           state->invoke_count, state->esp_nn_calls);
  tflmproof_make_label(scr, line, LV_ALIGN_BOTTOM_MID, 0, -48, 360, false);

  snprintf(line, sizeof(line), "VEC %s  %d SAMPLES",
           state->vec_passed ? "PASS" : "FAIL",
           state->vec_size);
  tflmproof_make_label(scr, line, LV_ALIGN_BOTTOM_MID, 0, -28, 360, false);

  tflmproof_make_label(scr, state->status, LV_ALIGN_BOTTOM_MID,
                       0, -8, 360, true);

  return OK;
}

static int tflmproof_create_phase_ui(FAR const char *title,
                                     FAR const char *detail,
                                     FAR const char *status)
{
  FAR lv_obj_t *scr = lv_screen_active();

  if (scr == NULL)
    {
      return -ENODEV;
    }

  tflmproof_style_screen(scr);
  tflmproof_make_label(scr, title, LV_ALIGN_TOP_MID,
                       0, 18, 360, true);
  tflmproof_make_label(scr, detail, LV_ALIGN_TOP_MID,
                       0, 48, 360, false);
  tflmproof_make_box(scr, 42, 94, 316, 82, 4);
  tflmproof_make_fill(scr, 72, 129, 256, 12);
  tflmproof_make_label(scr, "ESP32-S3 ESP-NN INT8", LV_ALIGN_BOTTOM_MID,
                       0, -42, 360, false);
  tflmproof_make_label(scr, status, LV_ALIGN_BOTTOM_MID,
                       0, -14, 360, true);
  return OK;
}

static int tflmproof_lvgl_start(FAR lv_nuttx_result_t *result)
{
  lv_nuttx_dsc_t info;

  memset(result, 0, sizeof(*result));

  if (lv_is_initialized())
    {
      tflmproof_log("tflmproof: LVGL is already initialized\n");
      return -EBUSY;
    }

  lv_init();
  lv_nuttx_dsc_init(&info);
  info.fb_path = TFLMPROOF_LCD_PATH;
  info.input_path = NULL;
  info.utouch_path = NULL;

  lv_nuttx_init(&info, result);
  if (result->disp == NULL)
    {
      tflmproof_log("tflmproof: lv_nuttx_init failed for %s\n",
                    TFLMPROOF_LCD_PATH);
      lv_deinit();
      return -ENODEV;
    }

  return OK;
}

static void tflmproof_lvgl_wait(FAR lv_nuttx_result_t *result, int duration)
{
  uint32_t start_ms;

  lv_refr_now(result->disp);
  start_ms = tflmproof_millis();

  while (duration == 0 ||
         tflmproof_millis() - start_ms < (uint32_t)duration * 1000)
    {
      lv_timer_handler();
      usleep(TFLMPROOF_TICK_MS * 1000);
    }

  lv_refr_now(result->disp);
}

static void tflmproof_lvgl_stop(FAR lv_nuttx_result_t *result)
{
  lv_nuttx_deinit(result);
  lv_deinit();
}

static int tflmproof_show_ui(FAR const struct tflmproof_state_s *state,
                             int duration)
{
  lv_nuttx_dsc_t info;
  lv_nuttx_result_t result;
  uint32_t start_ms;

  if (lv_is_initialized())
    {
      printf("tflmproof: LVGL is already initialized\n");
      return -EBUSY;
    }

  lv_init();
  lv_nuttx_dsc_init(&info);
  info.fb_path = TFLMPROOF_LCD_PATH;
  info.input_path = NULL;
  info.utouch_path = NULL;

  lv_nuttx_init(&info, &result);
  if (result.disp == NULL)
    {
      printf("tflmproof: lv_nuttx_init failed for %s\n",
             TFLMPROOF_LCD_PATH);
      lv_deinit();
      return -ENODEV;
    }

  if (tflmproof_create_ui(state) < 0)
    {
      printf("tflmproof: failed to create LVGL widgets\n");
      lv_nuttx_deinit(&result);
      lv_deinit();
      return -EINVAL;
    }

  lv_refr_now(result.disp);
  start_ms = tflmproof_millis();

  while (duration == 0 ||
         tflmproof_millis() - start_ms < (uint32_t)duration * 1000)
    {
      lv_timer_handler();
      usleep(TFLMPROOF_TICK_MS * 1000);
    }

  lv_refr_now(result.disp);
  lv_nuttx_deinit(&result);
  lv_deinit();
  return OK;
}

static void tflmproof_print_results(FAR const struct tflmproof_state_s *state)
{
  int i;

  tflmproof_log("tflmproof: backend esp-tflite-micro + ESP-NN enabled\n");
  tflmproof_log("tflmproof: model=%d bytes schema=%d runtime=%d arena=%d addr=%p\n",
                state->model_bytes, state->schema_version,
                TFLITE_SCHEMA_VERSION, state->arena_bytes, state->arena);
  tflmproof_log("tflmproof: input scale=%0.6f zero=%d output scale=%0.6f zero=%d\n",
                (double)state->input_scale, state->input_zero,
                (double)state->output_scale, state->output_zero);
  tflmproof_log("tflmproof: ESP-NN fully-connected calls=%d\n",
                state->esp_nn_calls);

  for (i = 0; i < TFLMPROOF_RESULTS; i++)
    {
      tflmproof_log("tflmproof: sample %d x=%0.3f xq=%d yq=%d y=%0.3f\n",
                    i, (double)state->results[i].x,
                    state->results[i].x_quantized,
                    state->results[i].y_quantized,
                    (double)state->results[i].y);
    }

  tflmproof_log("tflmproof: %s\n", state->status);
  if (state->passed)
    {
      tflmproof_log("\n=== TFLITE MICRO PROOF PASS ===\n");
    }
  else
    {
      tflmproof_log("\n=== TFLITE MICRO PROOF FAIL ===\n");
    }
}

/****************************************************************************
 * Public Functions
 ****************************************************************************/

extern "C" int main(int argc, FAR char *argv[])
{
  lv_nuttx_result_t lvresult;
  struct tflmproof_state_s state;
  int duration;
  int ret;
  int ui_ret;

  setvbuf(stdout, NULL, _IONBF, 0);
  tflmproof_log("tflmproof: command start\n");

  duration = tflmproof_duration(argc, argv);
  if (duration < 0)
    {
      return EXIT_FAILURE;
    }

  ui_ret = tflmproof_lvgl_start(&lvresult);
  if (ui_ret < 0)
    {
      return EXIT_FAILURE;
    }

  memset(&state, 0, sizeof(state));

  ui_ret = tflmproof_create_phase_ui("ESP-NN VEC", "OPT VS ANSI",
                                     "RUNNING VECTOR");
  if (ui_ret < 0)
    {
      tflmproof_lvgl_stop(&lvresult);
      return EXIT_FAILURE;
    }

  lv_refr_now(lvresult.disp);
  lv_timer_handler();
  usleep(250 * 1000);

  tflmproof_run_vec_smoke(&state);

  ui_ret = tflmproof_create_phase_ui("TFLM RUN", "ALLOCATE + INVOKE",
                                     "WAITING FOR MODEL");
  if (ui_ret < 0)
    {
      tflmproof_lvgl_stop(&lvresult);
      return EXIT_FAILURE;
    }

  lv_refr_now(lvresult.disp);
  lv_timer_handler();
  usleep(250 * 1000);

  ret = tflmproof_run_model(&state);
  ui_ret = tflmproof_create_ui(&state);
  if (ui_ret == OK)
    {
      tflmproof_lvgl_wait(&lvresult, duration);
    }

  tflmproof_lvgl_stop(&lvresult);
  tflmproof_print_results(&state);
  return ret == OK && ui_ret == OK ? EXIT_SUCCESS : EXIT_FAILURE;
}
