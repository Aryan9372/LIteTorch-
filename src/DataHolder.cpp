#include "../inc/DataHolder.hpp"
#include <random>
#include <sstream>
#include <fstream>
#include <iostream>
#include <algorithm>

namespace torch {

    DataHolder::DataHolder(const std::string& filepath, const std::vector<size_t>& target_shape): shape(target_shape) {
        std::ifstream file(filepath);

        if(!file.is_open()) {
            throw std::runtime_error("Couldn't open file: " + filepath);
        }

        size_t sz = 1;
        for(size_t i : shape) sz *= i;
        data.reserve(sz);

        std::string line;
        while(std::getline(file, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }

            std::stringstream ss(line);
            std::string value;

            while(std::getline(ss, value, ',')) {
                if(value.empty()) continue; 

                try {
                    data.push_back(std::stof(value));
                }
                catch (const std::exception& e) {
                    throw std::runtime_error("CSV conversion failed on token '" + value + "'. Terminating run...");
                }
            }
        }
        file.close();

        // 3. Verify consistency
        if(sz != data.size()) {
            throw std::runtime_error("The CSV file data size (" + std::to_string(data.size()) + 
                                     ") does not match expected shape total (" + std::to_string(sz) + ")");
        }
    } 


    DataHolder::DataHolder(const std::vector<size_t>& target_shape, InitType init_type, float constant): shape(target_shape) {
        size_t sz = 1;
        for(size_t i : shape) sz *= i;
        data.resize(sz);

        switch(init_type) {
            case InitType::Zero: {
                std::fill(data.begin(), data.end(), 0.0f);
                break;
            }
            case InitType::Constant: {
                std::fill(data.begin(), data.end(), constant);
                break;
            }
            case InitType::Xavier: {
                float cin, cout;

                if(shape.size() < 2) {
                    throw std::runtime_error("Xavier initialization failed...");
                }

                cin = shape[1];
                cout = shape[0];

                float stddev = std::sqrt(2.0f / (cin + cout));

                std::random_device rd;
                std::mt19937 gen(rd());
                std::normal_distribution<double> d(0.0, stddev);

                for(size_t i = 0; i < sz; i++) {
                    data[i] = d(gen);
                }

                break;
            }
            case InitType::He: {
                if(shape.empty()) throw std::runtime_error("He initializatoin failed...");

                float cin = shape[0];
                 
                float stddev = std::sqrt(2.0f / cin);

                std::random_device rd;
                std::mt19937 gen(rd());
                std::normal_distribution<double> d(0.0, stddev);

                for(size_t i = 0; i < sz; i++) {
                    data[i] = d(gen);
                }
                break;
            }
        }
    }

    float& DataHolder::operator[](size_t idx) {
        if(idx >= data.size()) throw std::runtime_error("out of bounds error, recieved index was (" + std::to_string(idx) + ")");
        return data[idx];
    }

    const float& DataHolder::operator[](size_t idx) const {
        if(idx >= data.size()) throw std::runtime_error("out of bounds error, recieved index was (" + std::to_string(idx) + ")");
        return data[idx];
    }


    //Currently only for matrices, not Tensors of higher order
    DataHolder DataHolder::get_columns(const std::vector<size_t>& idxs) const {

        if(idxs.empty()) throw std::runtime_error("idxs empty...");
        if(shape.size() < 2) throw std::runtime_error("Can only apply get_column on matrices, this DataHolder has shape.size() (" + std::to_string(shape.size()) + ")");
        for(size_t i : idxs) if(i >= shape[1]) throw std::runtime_error("bad index (" + std::to_string(i) + ") in idxs array");

        std::vector<size_t> new_shape = {shape[0], idxs.size()};
        std::vector<float> new_data;
        new_data.reserve(shape[0] * idxs.size());

        for(size_t i = 0; i < shape[0]; i++) {
            for(size_t idx : idxs) new_data.push_back(data[shape[1] * i + idx]);
        }

        return DataHolder(new_data, new_shape);
    }


    DataHolder DataHolder::get_rows(const std::vector<size_t>& idxs) const {

        if(idxs.empty()) throw std::runtime_error("idxs empty...");
        if(shape.size() < 2) throw std::runtime_error("Can only apply get_row on matrices, this DataHolder has shape.size() (" + std::to_string(shape.size()) + ")");
        for(size_t i : idxs) if(i >= shape[0]) throw std::runtime_error("bad index (" + std::to_string(i) + ") in idxs array");

        std::vector<size_t> new_shape = {idxs.size(), shape[1]};
        std::vector<float> new_data;
        new_data.resize(shape[1] * idxs.size());
        auto dest_it = new_data.begin();

        for(size_t i : idxs) {
            auto start_it = data.begin() + (i * shape[1]);
            int size = shape[1];
            std::copy(start_it, start_it + size, dest_it);
            dest_it += shape[1];
        }

        return DataHolder(new_data, new_shape);
    }

    void DataHolder::fill(float constant) {
        for(size_t i = 0; i < data.size(); i++) data[i] = constant;
    }
}