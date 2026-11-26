ingine_add_test(NAME model_data SOURCES test_model_data.cpp LIBS ingine_core)
# one real layer at a time (~1.1 GB of GPU memory)
ingine_add_test(NAME model_layer SOURCES test_layer.cpp LIBS ingine_model GPU MODEL TIMEOUT 600)
# the decode runtime (graphs, verify widths, rollback, pipelined steps, device-selected verify) and the Generator's
# stop/cancel/budget exactness on a synthetic model (< 2 GB of GPU memory)
ingine_add_test(NAME model_runtime SOURCES test_runtime.cpp LIBS ingine_model GPU TIMEOUT 600)
# prompt checkpoints with speculative decoding on the full model (~22 GB of GPU memory)
ingine_add_test(NAME model_reuse SOURCES test_reuse.cpp LIBS ingine_model GPU MODEL TIMEOUT 900)
# full-model parity against the Python engine's goldens (tools/goldens_model.py); ~20 GB of GPU memory
if(TARGET ingine-validate)
  set(_validate ingine-validate --model-dir ${INGINE_TEST_MODEL_DIR} --golden ${PROJECT_SOURCE_DIR}/tests/golden/model)
  # ampere-sm86 branch: original-model cases only (orig_*); the abl_* goldens need the ablation file, which this
  # branch never loads. INGINE_TEST_ABLATED_GOLDENS=ON restores the upstream case lists.
  option(INGINE_TEST_ABLATED_GOLDENS "model parity tests on the ablated goldens too" OFF)
  if(INGINE_TEST_ABLATED_GOLDENS)
    set(_all_cases)
    set(_greedy_cases --cases kv16_chat,kv16_t300 --min-top1 1)
    set(_path_cases --cases abl_kv8_t300)
    set(_spec_path_cases --cases abl_kv8)
  else()
    set(_all_cases --cases orig)
    set(_greedy_cases --cases orig_kv16_chat --min-top1 1)
    set(_path_cases --cases orig)
    set(_spec_path_cases --cases orig)
  endif()
  add_test(NAME model_parity COMMAND ${_validate} ${_all_cases})
  # exact greedy continuations only where the goldens have no near ties (long and FP8-cache cases flip at ties)
  add_test(NAME model_parity_generate COMMAND ${_validate} --generate ${_greedy_cases})
  add_test(NAME model_parity_spec COMMAND ${_validate} --generate --spec ${_greedy_cases})
  # long greedy paths of the Generator teacher-forced through a plain width-1 runtime: plain decoding exact;
  # speculative decoding as a rate over the four FP8-cache paths (12,000 tokens): single positions move by
  # several logits between kernel widths (30,000 tokens over all golden cases: 13-14 above 0.5 logits, 3 above
  # 2, in old and new verify kernels alike), a real bug moves most tokens
  add_test(NAME model_path COMMAND ${_validate} --path 1500 ${_path_cases})
  add_test(NAME model_path_spec COMMAND ${_validate} --path 3000 --spec ${_spec_path_cases} --max-gap-rate 15)
  set_tests_properties(model_parity model_parity_generate model_parity_spec model_path model_path_spec PROPERTIES
    LABELS "gpu;model" RESOURCE_LOCK gpu TIMEOUT 3600)
endif()
# image input on the full model: colours and text of images, prompt caches with images, an image over several
# prefill chunks (~22 GB of GPU memory)
if(TARGET ingine_serve AND TARGET ingine_kernels_vision)
  ingine_add_test(NAME model_vision SOURCES test_vision_generate.cpp LIBS ingine_model ingine_serve
                  LABELS vision GPU MODEL TIMEOUT 900)
endif()
