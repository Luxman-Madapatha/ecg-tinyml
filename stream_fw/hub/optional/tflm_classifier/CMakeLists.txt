# TensorFlow Lite Micro beat classifier for the Mode D hub. Built only with: idf.py -DWITH_TFLM=1 reconfigure build
# WHOLE_ARCHIVE keeps classifier_tflm.cc in the link: it registers itself at start-up, nothing calls it by name.
# esp-tflite-micro comes from idf_component.yml (downloaded on the first build).
idf_component_register(SRCS "classifier_tflm.cc" "model_data.cc"
                       INCLUDE_DIRS "."
                       REQUIRES ecg_stream esp_timer mbedtls
                       WHOLE_ARCHIVE)
# -O2 for the kernels' callers; the esp-nn optimised kernels are used automatically on the S3
target_compile_options(${COMPONENT_LIB} PRIVATE -O2)
