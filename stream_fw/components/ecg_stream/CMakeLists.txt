# Plain-C raw-stream code shared by the Mode D node, hub and host test.
# Reuses the Mode C detector and beat cutter (component ecg_dsp in analog_fw/components).
idf_component_register(SRCS "stream_rx.c" "stream_tx.c" "ecg_filter.c" "stream_proc.c" "classifier.c" "rhythm.c" "sqi.c" "ble_proto.c" "rf_shadow.c"
                       INCLUDE_DIRS "."
                       REQUIRES ecg_dsp)
