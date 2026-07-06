/****************************************************************************
 * apps/mlearning/tflite-micro/micword_model.cc
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 ****************************************************************************/

/****************************************************************************
 * Included Files
 ****************************************************************************/

/* The bundled hello_world proof and micro_speech example both export
 * g_model/g_model_len.  Compile the speech flatbuffer through this wrapper so
 * both demos can live in the same firmware image.
 */

#define g_model g_micword_model
#define g_model_len g_micword_model_len

#include "examples/micro_speech/main/model.cc"

