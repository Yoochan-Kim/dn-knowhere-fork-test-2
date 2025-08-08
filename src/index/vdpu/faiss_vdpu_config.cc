#include "faiss_vdpu_config.h"

namespace knowhere {

std::vector<size_t> parseVdpuCardIndices(const CFG_STRING& vdpu_card_index) {
    std::vector<size_t> indices;
    const std::string& str = vdpu_card_index.value_or("");
    std::istringstream ss(str);
    std::string token;
    
    while (std::getline(ss, token, ',')) {
        token.erase(std::remove_if(token.begin(), token.end(), ::isspace), token.end());
        
        if (token.empty()) {
            continue;
        }
        
        try {
            size_t value = std::stoull(token);
            indices.push_back(value);
        } catch (const std::invalid_argument& e) {
            LOG_KNOWHERE_WARNING_ << "Invalid card index format: " << token;
            // TODO(yoochan.kim): Consider throwing exception instead of skipping invalid tokens
            // KNOWHERE_THROW_FMT("Invalid card index format: %s", token.c_str());
        } catch (const std::out_of_range& e) {
            LOG_KNOWHERE_WARNING_ << "Card index out of range: " << token;
            // TODO(yoochan.kim): Consider throwing exception instead of skipping out-of-range tokens
            // KNOWHERE_THROW_FMT("Card index out of range: %s", token.c_str());
        }
    }
    
    return indices;
}

} // namespace knowhere