/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_EXAMPLES_105_ASCEND950_FAG_BACKWARD_DATA_IO_H
#define CATLASS_EXAMPLES_105_ASCEND950_FAG_BACKWARD_DATA_IO_H

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "securec.h"

namespace fab_data_io {

inline void CopyBytes(void* dst, size_t dstBytes, const void* src, size_t bytes)
{
    if (memcpy_s(dst, dstBytes, src, bytes) != EOK) {
        fprintf(stderr, "[FAB] copy failed: %zu byte(s) into a %zu byte buffer\n", bytes, dstBytes);
        std::abort();
    }
}

namespace mini_json {

struct Value {
    enum class Type
    {
        NUL,
        OBJ,
        ARR,
        STR,
        NUM,
        BOOL
    } type = Type::NUL;
    std::map<std::string, Value> obj;
    std::vector<Value> arr;
    std::string str;
    double num = 0;
    bool boolean = false;

    const Value* Find(const std::string& key) const
    {
        if (type != Type::OBJ)
            return nullptr;
        auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    }
    double AsNum() const
    {
        return type == Type::NUM ? num : 0;
    }
    const std::string& AsStr() const
    {
        return str;
    }
};

class Parser {
public:
    explicit Parser(const std::string& s) : s_(s)
    {}
    bool Parse(Value& out)
    {
        pos_ = 0;
        return ParseValue(out);
    }

private:
    const std::string& s_;
    size_t pos_ = 0;

    void SkipWs()
    {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) {
            pos_++;
        }
    }
    bool ParseValue(Value& v)
    {
        SkipWs();
        if (pos_ >= s_.size())
            return false;
        char c = s_[pos_];
        if (c == '{')
            return ParseObj(v);
        if (c == '[')
            return ParseArr(v);
        if (c == '"') {
            v.type = Value::Type::STR;
            return ParseStr(v.str);
        }
        if (c == 't' || c == 'f') {
            v.type = Value::Type::BOOL;
            return ParseBool(v.boolean);
        }
        return ParseNum(v);
    }
    bool ParseObj(Value& v)
    {
        v.type = Value::Type::OBJ;
        pos_++;
        SkipWs();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            pos_++;
            return true;
        }
        while (pos_ < s_.size()) {
            SkipWs();
            if (s_[pos_] != '"')
                return false;
            std::string key;
            if (!ParseStr(key))
                return false;
            SkipWs();
            if (pos_ >= s_.size() || s_[pos_] != ':')
                return false;
            pos_++;
            Value val;
            if (!ParseValue(val))
                return false;
            v.obj[key] = std::move(val);
            SkipWs();
            if (pos_ >= s_.size())
                return false;
            if (s_[pos_] == ',') {
                pos_++;
                continue;
            }
            if (s_[pos_] == '}') {
                pos_++;
                return true;
            }
            return false;
        }
        return false;
    }
    bool ParseArr(Value& v)
    {
        v.type = Value::Type::ARR;
        pos_++;
        SkipWs();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            pos_++;
            return true;
        }
        while (pos_ < s_.size()) {
            Value val;
            if (!ParseValue(val))
                return false;
            v.arr.push_back(std::move(val));
            SkipWs();
            if (pos_ >= s_.size())
                return false;
            if (s_[pos_] == ',') {
                pos_++;
                continue;
            }
            if (s_[pos_] == ']') {
                pos_++;
                return true;
            }
            return false;
        }
        return false;
    }
    bool ParseStr(std::string& out)
    {
        pos_++;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"')
                return true;
            if (c == '\\') {
                if (pos_ >= s_.size())
                    return false;
                char e = s_[pos_++];
                if (e == 'n')
                    out += '\n';
                else if (e == 't')
                    out += '\t';
                else if (e == 'r')
                    out += '\r';
                else
                    out += e;
            } else {
                out += c;
            }
        }
        return false;
    }
    bool ParseBool(bool& out)
    {
        if (s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            out = true;
            return true;
        }
        if (s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            out = false;
            return true;
        }
        return false;
    }
    bool ParseNum(Value& v)
    {
        size_t start = pos_;
        if (pos_ < s_.size() && (s_[pos_] == '-' || s_[pos_] == '+'))
            pos_++;
        bool any = false;
        while (pos_ < s_.size() && (isdigit((unsigned char)s_[pos_]) || s_[pos_] == '.' || s_[pos_] == 'e' ||
                                    s_[pos_] == 'E' || s_[pos_] == '-' || s_[pos_] == '+')) {
            any = true;
            pos_++;
        }
        if (!any)
            return false;
        v.type = Value::Type::NUM;
        v.num = strtod(s_.c_str() + start, nullptr);
        return true;
    }
};

} // namespace mini_json

inline float HalfToFloat(uint16_t h)
{
    uint32_t sign = (h >> 15) & 1u;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t fbits;
    if (exp == 0) {
        if (mant == 0) {
            fbits = sign << 31;
        } else {
            uint32_t m = mant;
            int32_t s = 0;
            while (!(m & 0x400u)) {
                m <<= 1;
                s++;
            }
            uint32_t eField = 113u - (uint32_t)s;
            fbits = (sign << 31) | (eField << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        fbits = (sign << 31) | (0xFFu << 23) | (mant << 13);
    } else {
        fbits = (sign << 31) | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float out;
    CopyBytes(&out, sizeof(out), &fbits, sizeof(fbits));
    return out;
}

inline float Bf16ToFloat(uint16_t h)
{
    uint32_t fbits = (uint32_t)h << 16;
    float out;
    CopyBytes(&out, sizeof(out), &fbits, sizeof(fbits));
    return out;
}

inline bool ReadFileBytes(const std::string& path, std::vector<uint8_t>& out)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        fprintf(stderr, "[ERROR] open %s failed\n", path.c_str());
        return false;
    }
    f.seekg(0, std::ios::end);
    const std::streamoff end = f.tellg();
    if (!f || end < 0) {
        fprintf(stderr, "[ERROR] seek %s failed\n", path.c_str());
        return false;
    }
    const size_t n = (size_t)end;
    f.seekg(0, std::ios::beg);
    out.resize(n);
    f.read((char*)out.data(), n);
    return f.good() || n == 0;
}

struct CaseMeta {
    int64_t batch = 0;
    int64_t qHeads = 0;
    int64_t kvHeads = 0;
    int64_t headSize = 0;
    int64_t totalQ = 0;
    int64_t totalKv = 0;
    float scale = 1.0f;
    float maskMin = -40000.0f;
    bool causal = false;
    bool isBf16 = false;
    std::string dtype;
    std::vector<int64_t> cuQ;
    std::vector<int64_t> cuKv;
};

inline bool LoadMeta(const std::string& dir, CaseMeta& m)
{
    std::vector<uint8_t> jbytes;
    if (!ReadFileBytes(dir + "/shape_info.json", jbytes))
        return false;
    mini_json::Value root;
    if (!mini_json::Parser(std::string((char*)jbytes.data(), jbytes.size())).Parse(root)) {
        fprintf(stderr, "[ERROR] parse shape_info.json failed\n");
        return false;
    }
    auto getNum = [&](const char* k) -> double {
        const mini_json::Value* v = root.Find(k);
        return v ? v->AsNum() : 0;
    };
    const mini_json::Value* cuArr = root.Find("cu_seqlens");
    const mini_json::Value* dtype = root.Find("dtype");
    const mini_json::Value* mask = root.Find("mask");
    m.batch = (int64_t)getNum("batch");
    m.qHeads = (int64_t)getNum("qheadnum");
    m.kvHeads = (int64_t)getNum("kvheadnum");
    m.headSize = (int64_t)getNum("headsize");
    m.totalQ = (int64_t)getNum("total_q");
    m.totalKv = (int64_t)getNum("total_kv");
    m.scale = (float)getNum("scale");
    const mini_json::Value* mm = root.Find("mask_min_value");
    if (mm)
        m.maskMin = (float)mm->AsNum();
    m.dtype = dtype ? dtype->AsStr() : std::string();
    m.isBf16 = (m.dtype == "bf16");
    m.causal = mask && mask->AsStr() == "causal";
    if (!cuArr || cuArr->type != mini_json::Value::Type::ARR || (int64_t)cuArr->arr.size() != m.batch + 1) {
        fprintf(stderr, "[ERROR] cu_seqlens missing/mismatched\n");
        return false;
    }
    m.cuQ.resize(m.batch + 1);
    m.cuKv.resize(m.batch + 1);
    for (int64_t i = 0; i <= m.batch; i++) {
        m.cuQ[i] = (int64_t)cuArr->arr[i].AsNum();
        m.cuKv[i] = m.cuQ[i];
    }
    return true;
}

} // namespace fab_data_io

#endif
