#pragma once
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

inline std::vector<uint64_t> readmemh_u64(const std::string& path) {
    std::ifstream fin(path);
    if (!fin) throw std::runtime_error("Cannot open " + path);
    std::vector<uint64_t> out;
    std::string line;
    while (std::getline(fin, line)) {
        auto pos = line.find("//");
        if (pos != std::string::npos) line = line.substr(0, pos);
        std::istringstream iss(line);
        std::string tok;
        while (iss >> tok) {
            out.push_back(std::stoull(tok, nullptr, 16));
        }
    }
    return out;
}

inline std::vector<uint8_t> readmemh_u8(const std::string& path) {
    auto raw = readmemh_u64(path);
    std::vector<uint8_t> out(raw.size());
    for (size_t i = 0; i < raw.size(); i++) out[i] = static_cast<uint8_t>(raw[i] & 0xFFu);
    return out;
}

inline std::vector<uint16_t> readmemh_u16(const std::string& path) {
    auto raw = readmemh_u64(path);
    std::vector<uint16_t> out(raw.size());
    for (size_t i = 0; i < raw.size(); i++) out[i] = static_cast<uint16_t>(raw[i] & 0xFFFFu);
    return out;
}

inline std::vector<int16_t> readmemh_s16(const std::string& path) {
    auto raw = readmemh_u64(path);
    std::vector<int16_t> out(raw.size());
    for (size_t i = 0; i < raw.size(); i++) out[i] = static_cast<int16_t>(raw[i] & 0xFFFFu);
    return out;
}

inline std::vector<int32_t> readmemh_s32(const std::string& path) {
    auto raw = readmemh_u64(path);
    std::vector<int32_t> out(raw.size());
    for (size_t i = 0; i < raw.size(); i++) out[i] = static_cast<int32_t>(raw[i] & 0xFFFFFFFFu);
    return out;
}
