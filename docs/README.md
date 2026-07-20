# Figures

Generated plots from the UL-gap DPD / power-calibration simulation. All are
reproducible by running the corresponding functions in the source modules.

| Figure | Produced by | What it shows |
|--------|-------------|---------------|
| ![SNR sweep](run_1_snr_sweep.png)<br>`run_1_snr_sweep.png` | `dpd_analysis_basic.run_1()` | EVM (before/after DPD) and residual power error vs observation-receiver SNR. |
| ![QAM sweep](run_2_qam_sweep.png)<br>`run_2_qam_sweep.png` | `dpd_analysis_basic.run_2()` | EVM and power error vs QAM order (4…256) for several fixed SNRs. |
| ![QAM constellations](qam_constellations.png)<br>`qam_constellations.png` | `dpd_analysis_basic.show_constellation()` | The 4/16/32/64/128/256-QAM constellations (square and cross). |
| ![Pulse-shaping filters](pulse_shaping_filters.png)<br>`pulse_shaping_filters.png` | `pulse_shaping.draw()` | Impulse and magnitude responses of the RRC / RC / Gaussian / sinc filters. |
| ![Power-cal comparison](fig_powercal_compare.png)<br>`fig_powercal_compare.png` | `dpd_power_calibration_test.py` | Comparison of power-calibration modes (none / sequential / interleaved). |
| ![Model complexity](run_3_model_complexity.png)<br>`run_3_model_complexity.png` | *(legacy)* DPD model order/memory sweep | EVM vs DPD polynomial order and memory depth per SNR. Kept for reference; the generating experiment is not in the current `dpd_analysis_basic.py`. |
