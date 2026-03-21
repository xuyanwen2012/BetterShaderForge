# ShaderForge task runner

# Remove all LLM-generated artifacts (reset to pre-run state)
clean:
    rm -rf artifacts/
    rm -rf results/
    rm -f lessons.jsonl
    rm -f gpu_profile.json
    rm -f harness/shaders/metrics_baseline_*.json
    rm -f harness/shaders/matmul_naive.comp.spv
    @echo "Cleaned all generated artifacts."

# Archive current run to archive/<timestamp>
archive:
    #!/usr/bin/env bash
    ts=$(date +"%Y%m%d_%H%M%S")
    dest="archive/${ts}"
    mkdir -p "${dest}"
    [ -d artifacts ] && mv artifacts "${dest}/"
    [ -d results ] && mv results "${dest}/"
    [ -f lessons.jsonl ] && mv lessons.jsonl "${dest}/"
    [ -f gpu_profile.json ] && cp gpu_profile.json "${dest}/"
    [ -f harness/shaders/matmul_naive.comp.spv ] && cp harness/shaders/matmul_naive.comp.spv "${dest}/"
    for f in harness/shaders/metrics_baseline_*.json; do
        [ -f "$f" ] && cp "$f" "${dest}/"
    done
    echo "Archived to ${dest}/"
