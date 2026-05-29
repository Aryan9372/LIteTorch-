#pragma once
#include <vector>
#include <string>

namespace torch {
    enum class InitType {
        Xavier,
        He,
        Constant,
        Zero
    };

    class DataHolder {

        public:
        std::vector<float> data;
        std::vector<size_t> shape;

        DataHolder(const std::vector<float>& data, const std::vector<size_t>& target_shape)
                : data(data), shape(target_shape) {};
        DataHolder(const std::string& filepath, const std::vector<size_t>& target_shape);
        DataHolder(const std::vector<size_t>& target_shape, InitType init_type, float constant = 0.0f);

        void fill(float constant);
        float& operator[](size_t idx);
        const float& operator[](size_t idx) const;
        
        DataHolder get_columns(const std::vector<size_t>& idxs) const;
        DataHolder get_rows(const std::vector<size_t>& idxs) const;

    };

}