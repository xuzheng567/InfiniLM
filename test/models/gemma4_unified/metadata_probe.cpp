#include "csrc/models/gemma4_unified/gemma4_unified_checkpoint.hpp"
#include <fstream>
#include <iostream>

int main(int argc, char **argv) {
    try {
        if (argc < 2 || argc > 3) {
            return 2;
        }
        nlohmann::json json;
        std::ifstream(argv[1]) >> json;
        const infinilm::models::gemma4_unified::Gemma4UnifiedConfig config(json);
        if (argc == 3) {
            nlohmann::json header;
            std::ifstream(argv[2]) >> header;
            infinilm::models::gemma4_unified::validate_checkpoint_header(config, header);
        }
        nlohmann::json result;
        result["tensor_count"] = infinilm::models::gemma4_unified::checkpoint_shapes(config).size();
        result["layers"] = nlohmann::json::array();
        for (size_t i = 0; i < config.num_layers(); ++i) {
            const auto attention = config.attention(i);
            result["layers"].push_back({{"sliding", attention.sliding}, {"head_dim", attention.head_dim}, {"kv_heads", attention.kv_heads}, {"rotary_dim", attention.rotary_dim}, {"key_equals_value", attention.key_equals_value}});
        }
        std::cout << result.dump() << '\n';
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
