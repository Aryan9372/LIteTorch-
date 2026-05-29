#pragma once
#include <iostream>
#include <memory>
#include <vector>
#include <numeric>
#include "Optim.hpp"
#include "DataHolder.hpp"
#include <unordered_set>

namespace torch {
    class Node;
    class Optimizer;
    class TensorData;
    using Tensor = std::shared_ptr<TensorData>;

    class TensorData : public std::enable_shared_from_this<TensorData> {
        public:
            std::shared_ptr<DataHolder> datapointer;
            std::shared_ptr<DataHolder> gradpointer;
            std::shared_ptr<Node> op_node;
            std::shared_ptr<Optimizer> optimizer;


            std::vector<size_t> shape;
            bool requires_optimizer;
            bool requires_grad;
            
            

            TensorData(const std::vector<float>& d, const std::vector<size_t>& s); //For initializing input and output Tensors that are small enough for hardcoding
            TensorData(const std::string& filepath, const std::vector<size_t>& s);
            TensorData(const std::vector<size_t>& s, 
                std::shared_ptr<Optimizer> optmzr = std::make_shared<SGD>(), InitType init_type = InitType::Zero, float constant = 0.0f);
            
            TensorData(const std::vector<size_t>& s, 
                InitType init_type = InitType::Zero, float constant = 0.0f);

            void set_grad_to_unity();
            void backward();
            void forward(std::unordered_set<Tensor>& vis);
            void step();
            void topo_sort(std::unordered_set<Tensor>& vis, std::vector<Tensor>& topo_sort_array);
            void zero_grad();

            size_t size() const;
            void print() const;
    };
    Tensor make_tensor(const std::vector<float>& d, const std::vector<size_t>& s);
    Tensor make_tensor(const std::string& filepath, const std::vector<size_t>& s);
    Tensor make_tensor(const std::vector<size_t>& s,
                std::shared_ptr<Optimizer> optmzr = std::make_shared<SGD>(), InitType init_type = InitType::Zero, float constant = 0.0f);
    Tensor make_tensor(const std::vector<size_t>& s, InitType init_type = InitType::Zero, float constant = 0.0f);
    Tensor zeros(const std::vector<size_t>& s);
    std::vector<Tensor> get_topo_sort(Tensor T);
}