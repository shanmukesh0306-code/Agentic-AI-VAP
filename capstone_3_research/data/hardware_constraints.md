# ECE Edge AI Hardware Deployment Constraints
- Maximum SRAM memory footprint for Cortex-M / ESP32-S3 class edge MCUs: sram_kb <= 256 KB.
- Maximum continuous active inference power envelope for battery-powered IoT nodes: power_mw <= 150.0 mW.
- INT8 symmetric post-training quantization is mandatory to fit activation buffers within 256 KB SRAM.
- Real-time closed-loop control targets require end-to-end inference latency_ms <= 50.0 ms alongside f1_score >= 0.85.
- Any benchmark entry containing null, NaN, Inf, or non-numeric hardware metrics must be quarantined before Pareto ranking.
