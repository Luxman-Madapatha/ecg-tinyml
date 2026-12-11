# Plain-C signal processing shared by the Mode C player and sampler (and the host test).
idf_component_register(SRCS "pan_tompkins.c" "beat_seg.c" "analog_image.c"
                       INCLUDE_DIRS "." "../../../generator")
