"""Retain the upstream ABI and add explicit per-position sequence IDs for paired decoding."""
from pathlib import Path
import subprocess
root=Path(__file__).parent/'upstream'
name='haru_llama/haru_llama/csrc/bridge.cpp'
s=subprocess.check_output(['git','-C',str(root),'show','HEAD:'+name],text=True)
s=s.replace('#include <cstring>', '#include <cstring>\n#include <cstdlib>')
s=s.replace('if (gpu_expert_layers > 0) {','''const bool pair = std::getenv("HARU_PAIR") != nullptr;
        std::vector<float> split(llama_max_devices(), 0.0f);
        if (pair) {
            // With 48 blocks plus output, this puts blocks 0..23 on CUDA0.
            split[0] = 24.0f;
            split[1] = 25.0f;
            mp.tensor_split = split.data();
        }
        if (gpu_expert_layers > 0) {''').replace('experts += (layer ? "|" : "") + std::to_string(layer);','''{
                    const int first = std::getenv("HARU_FIRST_GPU_LAYERS") ? std::atoi(std::getenv("HARU_FIRST_GPU_LAYERS")) : gpu_expert_layers / 2;
                    const int index = pair && layer >= first ? 24 + layer - first : layer;
                    experts += (layer ? "|" : "") + std::to_string(index);
                }''')
s=s.replace('cp.n_seq_max = 1;', 'cp.n_seq_max = pair ? 2 : 1;')
s=s.replace('int haru_llama_forward(void * handle, const float * x, int n, int start, float * out) {','int haru_llama_forward_ids(void * handle, const float * x, int n, const int32_t * positions, int32_t * sequences, float * out) {')
s=s.replace('pos[size_t(axis) * n + i] = start + i;', 'pos[size_t(axis) * n + i] = positions[i];').replace('llama_seq_id seq = 0;\n        std::vector<llama_seq_id *> seq_ids(n, &seq);','std::vector<llama_seq_id *> seq_ids(n);\n        for (int i=0; i<n; ++i) seq_ids[i] = &sequences[i];')
s=s.replace('}  // extern "C"','''// Drop only the independent text planner, including its recurrent state.
bool haru_llama_clear_planner(void * handle) {
    return llama_memory_seq_rm(llama_get_memory(static_cast<Engine *>(handle)->ctx), 1, -1, -1);
}
// Single-sequence compatibility with the unmodified upstream Python engine.
int haru_llama_forward(void * handle, const float * x, int n, int start, float * out) {
    std::vector<int32_t> pos(n), seq(n, 0);
    for (int i=0; i<n; ++i) pos[i] = start + i;
    return haru_llama_forward_ids(handle, x, n, pos.data(), seq.data(), out);
}
}  // extern "C"''')
(root/name).write_text(s)
