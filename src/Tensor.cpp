#include "../inc/Node.hpp"
#include "../inc/Tensor.hpp"
#include "../inc/Optim.hpp"
#include <stdexcept>
#include <random>
#include <algorithm>


namespace torch {

    TensorData::TensorData(const std::vector<float>& d, const std::vector<size_t>& s) 
    :shape(s), op_node(nullptr), gradpointer(nullptr), requires_grad(false), optimizer(nullptr), requires_optimizer(false)  {

        size_t sz = 1;
        for(size_t dim : shape) sz *= dim;
        if(d.size() != sz) {
            throw std::runtime_error("Data size does not match shape dimensions mapping"); 
        }

        datapointer = std::make_shared<DataHolder> (d, s);
    }

    size_t TensorData::size() const {
        return datapointer->data.size();
    }


    TensorData::TensorData(const std::string& filepath, const std::vector<size_t>& s) 
    :shape(s), op_node(nullptr), gradpointer(nullptr), requires_grad(false), optimizer(nullptr), requires_optimizer(false) {

        size_t sz = 1;
        for(size_t dim : shape) sz *= dim;

        datapointer = std::make_shared<DataHolder> (filepath, s);

    }

    TensorData::TensorData(const std::vector<size_t>& s, std::shared_ptr<Optimizer> optmzr,
         InitType init_type, float constant)
    : shape(s), optimizer(std::shared_ptr<Optimizer> (optmzr->clone())), requires_grad(true), op_node(nullptr), requires_optimizer(true) {
        datapointer = std::make_shared<DataHolder> (s, init_type, constant);
        gradpointer = std::make_shared<DataHolder> (s, InitType::Zero);
    }

    TensorData::TensorData(const std::vector<size_t>& s, InitType init_type, float constant) 
    : shape(s), optimizer(nullptr), requires_grad(true), op_node(nullptr), requires_optimizer(false) {
        datapointer = std::make_shared<DataHolder> (s, init_type, constant);
        gradpointer = std::make_shared<DataHolder> (s, InitType::Zero);
    }
    
    void TensorData::print() const {
        std::cout << "Tensor Shape: [";
        for (size_t i = 0; i < shape.size(); ++i) {
            std::cout << shape[i] << (i == shape.size() - 1 ? "" : ", ");
        }
        std::cout << "]\n Data: [ ";
        for (float val : datapointer->data) std::cout << val << " ";
        std::cout << "]\n";
        if (requires_grad) {
            std::cout << " Grad: [ ";
            for (float g : gradpointer->data) std::cout << g << " ";
            std::cout << "]\n";
        }
    }

    void TensorData::set_grad_to_unity() {
        if(!requires_grad) throw std::runtime_error("Tensor doesn't need grad and has gradptr = nullptr");
        gradpointer = std::make_shared<DataHolder> (shape, InitType::Constant, 1.0f);
    }

    void TensorData::zero_grad() {
        if(requires_grad) gradpointer->fill(0.0f);
    }

    Tensor make_tensor(const std::vector<float>& d, const std::vector<size_t>& s) {
        return std::make_shared<TensorData> (d, s);
    }

    Tensor make_tensor(const std::string& filepath, const std::vector<size_t>& s) {
        return std::make_shared<TensorData> (filepath, s);
    }

    Tensor make_tensor(const std::vector<size_t>& s, std::shared_ptr<Optimizer> optmzr, 
                        InitType init_type, float constant) {
                            return std::make_shared<TensorData> (s,std::shared_ptr<Optimizer> (optmzr->clone()),init_type,constant);
                        }

    Tensor make_tensor(const std::vector<size_t>& s, InitType init_type, float constant) {
        return std::make_shared<TensorData> (s, init_type, constant);
    }

    Tensor zeros(const std::vector<size_t>& s) {
        size_t sz = 1;
        for(size_t i : s) sz *= i;
        return std::make_shared<TensorData> (std::vector<float>(sz), s);
    }

    void TensorData::backward() {
        if(!op_node) return;
        op_node->backward(shared_from_this());
    }

    void TensorData::forward(std::unordered_set<Tensor>& vis) {
        if(!op_node) return;
        op_node->forward(shared_from_this(), vis);
        vis.insert(shared_from_this());
    }

    void TensorData::step() {
        if(requires_optimizer) optimizer->step(datapointer, gradpointer);
    }

    void TensorData::topo_sort(std::unordered_set<Tensor>& vis, std::vector<Tensor>& topo_sort_array) {
        if(vis.find(shared_from_this()) != vis.end()) return;
        if(op_node) op_node->topo_sort(vis, topo_sort_array);
        vis.insert(shared_from_this());
        topo_sort_array.push_back(shared_from_this());
    }

    std::vector<Tensor> get_topo_sort(Tensor T) {
        std::unordered_set<Tensor> vis;
        std::vector<Tensor> topo_sort_array;
        T->topo_sort(vis, topo_sort_array);
        return topo_sort_array;
    }
}