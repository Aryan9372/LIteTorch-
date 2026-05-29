#include "../inc/Ops.hpp"
#include <stdexcept>
#include <cmath>
#include <algorithm>
#include "C:/OpenBLAS/include/cblas.h"

namespace torch {


    //Node initializers
    Tensor add(Tensor T1, Tensor T2) {
        if(T1->shape != T2->shape) {
            throw std::runtime_error("cannot add two tensors with differnt dimensions");
        }
        size_t sz = T1->size();
        std::vector<size_t> shape = T1->shape;
        bool req_grad = T1->requires_grad || T2->requires_grad;
        Tensor out;
        if(req_grad) {
            out = make_tensor(shape, InitType::Zero);
        }
        else {
            out = zeros(shape);
        }
        out->op_node = std::make_shared<AddNode> (T1, T2);
        return out;
    }

    Tensor mul(Tensor T1, Tensor T2) {
        if(T1->shape != T2->shape) {
            throw std::runtime_error("cannot multiply two tensors with differnt dimensions");
        }
        size_t sz = T1->size();
        std::vector<size_t> shape = T1->shape;
        bool req_grad = T1->requires_grad || T2->requires_grad;
        Tensor out;
        if(req_grad) {
            out = make_tensor(shape, InitType::Zero);
        }
        else {
            out = zeros(shape);
        }
        out->op_node = std::make_shared<MulNode> (T1, T2);
        return out;
    }

    Tensor matmul(Tensor T1, Tensor T2) {
        if(T1->shape.size() < 2 || T2->shape.size() < 2) throw std::runtime_error("Second dimension missing");
        if(T1->shape[1] != T2->shape[0]) {
            throw std::runtime_error("cannot multiply two tensors with differnt dimensions");
        }
        std::vector<size_t> shape = {T1->shape[0], T2->shape[1]};
        bool req_grad = T1->requires_grad || T2->requires_grad;
        Tensor out;
        if(req_grad) {
            out = make_tensor(shape, InitType::Zero);
        }
        else {
            out = zeros(shape);
        }
        out->op_node = std::make_shared<MatMulNode> (T1, T2);
        return out;
    }

    Tensor broadcast(Tensor T1, Tensor T2) {
        if(T1->datapointer->data.size() % T2->datapointer->data.size() != 0) throw std::runtime_error("Cannot tile tensor of size (" + 
            std::to_string(T2->datapointer->data.size()) + ") with tensor of size (" + std::to_string(T1->datapointer->data.size()) + ")");
        std::vector<size_t> shape = T1->shape;
        bool req_grad = T1->requires_grad || T2->requires_grad;
        Tensor out;
        if(req_grad) {
            out = make_tensor(shape, InitType::Zero);
        }
        else {
            out = zeros(shape);
        }
        out->op_node = std::make_shared<BroadCastNode> (T1, T2);
        return out;
    }

    Tensor relu(Tensor T1) {
        size_t sz = T1->size();
        std::vector<size_t> shape = T1->shape;
        bool req_grad = T1->requires_grad;
        Tensor out;
        if(req_grad) {
            out = make_tensor(shape, InitType::Zero);
        }
        else {
            out = zeros(shape);
        }
        out->op_node = std::make_shared<ReLUNode> (T1);
        return out;
    }

    Tensor sum(Tensor T1) {
        bool req_grad = T1->requires_grad;
        Tensor out;
        if(req_grad) {
            out = make_tensor({1}, InitType::Zero);
        }
        else {
            out = zeros({1});
        }
        out->op_node = std::make_shared<SumNode> (T1);
        return out;
    }

    Tensor square(Tensor T1) {
        size_t sz = T1->size();
        std::vector<size_t> shape = T1->shape;
        bool req_grad = T1->requires_grad;
        Tensor out;
        if(req_grad) {
            out = make_tensor(shape, InitType::Zero);
        }
        else {
            out = zeros(shape);
        }
        out->op_node = std::make_shared<SquareNode> (T1);
        return out;
    }

    Tensor log(Tensor T1) {
        size_t sz = T1->size();
        std::vector<size_t> shape = T1->shape;
        bool req_grad = T1->requires_grad;
        Tensor out;
        if(req_grad) {
            out = make_tensor(shape, InitType::Zero);
        }
        else {
            out = zeros(shape);
        }
        out->op_node = std::make_shared<LogNode> (T1);
        return out;
    }

    Tensor sigmoid(Tensor T1) {
        size_t sz = T1->size();
        std::vector<size_t> shape = T1->shape;
        bool req_grad = T1->requires_grad;
        Tensor out;
        if(req_grad) {
            out = make_tensor(shape, InitType::Zero);
        }
        else {
            out = zeros(shape);
        }
        out->op_node = std::make_shared<SigmoidNode> (T1);
        return out;
    }

    Tensor neg(Tensor T1) {
        size_t sz = T1->size();
        std::vector<size_t> shape = T1->shape;
        bool req_grad = T1->requires_grad;
        Tensor out;
        if(req_grad) {
            out = make_tensor(shape, InitType::Zero);
        }
        else {
            out = zeros(shape);
        }
        out->op_node = std::make_shared<NegNode> (T1);
        return out;
    }

    Tensor scalar_add(Tensor T1, float constant) {
        size_t sz = T1->size();
        std::vector<size_t> shape = T1->shape;
        bool req_grad = T1->requires_grad;
        Tensor out;
        if(req_grad) {
            out = make_tensor(shape, InitType::Zero);
        }
        else {
            out = zeros(shape);
        }
        out->op_node = std::make_shared<ScalarAddNode> (T1, constant);
        return out;
    }

    Tensor scalar_mul(Tensor T1, float constant) {
        size_t sz = T1->size();
        std::vector<size_t> shape = T1->shape;
        bool req_grad = T1->requires_grad;
        Tensor out;
        if(req_grad) {
            out = make_tensor(shape, InitType::Zero);
        }
        else {
            out = zeros(shape);
        }
        out->op_node = std::make_shared<ScalarMulNode> (T1, constant);
        return out;
    }

    Tensor softmax(Tensor T1) {
        size_t sz = T1->size();
        std::vector<size_t> shape = T1->shape;
        bool req_grad = T1->requires_grad;
        Tensor out;
        if(req_grad) {
            out = make_tensor(shape, InitType::Zero);
        }
        else {
            out = zeros(shape);
        }
        out->op_node = std::make_shared<SoftMaxNode> (T1);
        return out;
    }

    //forward methods
    void AddNode::forward(Tensor T, std::unordered_set<Tensor>& vis) {
        if(vis.find(T1) == vis.end()) T1->forward(vis);
        if(vis.find(T2) == vis.end()) T2->forward(vis);
        size_t sz = T->size();
        float *t = T->datapointer->data.data(), *t2 = T2->datapointer->data.data();
        std::copy(T1->datapointer->data.begin(), T1->datapointer->data.end(), T->datapointer->data.begin());
        cblas_saxpy(sz, 1.0f, t2, 1, t, 1);
    }

    void MulNode::forward(Tensor T, std::unordered_set<Tensor>& vis) {
        if(vis.find(T1) == vis.end()) T1->forward(vis);
        if(vis.find(T2) == vis.end()) T2->forward(vis);
        size_t sz = T->size();
        float *t = T->datapointer->data.data(), *t1 = T1->datapointer->data.data(),  *t2 = T2->datapointer->data.data();
        for(size_t i = 0; i < sz; i++) {
            t[i] = t1[i] * t2[i];
        }
    }

    void MatMulNode::forward(Tensor T, std::unordered_set<Tensor>& vis) {
        if(vis.find(T1) == vis.end()) T1->forward(vis);
        if(vis.find(T2) == vis.end()) T2->forward(vis);
        if(T1->shape.size() < 2 || T2->shape.size() < 2) throw std::runtime_error("Second dimension missing");
        if(T1->shape[1] != T2->shape[0]) throw std::runtime_error("Dimension mismatch");
        size_t M = T1->shape[0];
        size_t K = T1->shape[1];
        size_t N = T2->shape[1];
        size_t sz = T->size();
        cblas_sgemm(
            CblasRowMajor, 
            CblasNoTrans,  
            CblasNoTrans,  
            M,            
            N,           
            K,             
            1.0f,       
            T1->datapointer->data.data(),
            K,            
            T2->datapointer->data.data(),
            N,            
            0.0f,        
            T->datapointer->data.data(), 
            N             
        );
    }

    void BroadCastNode::forward(Tensor T, std::unordered_set<Tensor>& vis) {
        if(vis.find(T1) == vis.end()) T1->forward(vis);
        if(vis.find(T2) == vis.end()) T2->forward(vis);
        size_t sz = T1->size(), tile_sz = T2->size();
        float *t = T->datapointer->data.data(),*t1 = T1->datapointer->data.data(), *t2 = T2->datapointer->data.data();
        for(size_t i = 0; i < sz; i++) {
            size_t j = i % tile_sz;
            t[i] = t1[i] + t2[j];
        }
    }

    void ReLUNode::forward(Tensor T, std::unordered_set<Tensor>& vis) {
        if(vis.find(T1) == vis.end()) T1->forward(vis);
        size_t sz = T->size();
        for(size_t i = 0; i < sz; i++) {
            T->datapointer->data[i] = (T1->datapointer->data[i] > 0 ? T1->datapointer->data[i] : 0.0f);
        }
    }

    void LogNode::forward(Tensor T, std::unordered_set<Tensor>& vis) {
        if(vis.find(T1) == vis.end()) T1->forward(vis);
        size_t sz = T->size();
        for(size_t i = 0; i < sz; i++) {
            T->datapointer->data[i] = std::log(std::max(T1->datapointer->data[i],1e-8f));
        }
    }

    void SigmoidNode::forward(Tensor T, std::unordered_set<Tensor>& vis) {
        if(vis.find(T1) == vis.end()) T1->forward(vis);
        size_t sz = T->size();
        for(size_t i = 0; i < sz; i++) {
            T->datapointer->data[i] = 1.0f / (1.0f + std::exp(-T1->datapointer->data[i]));
        }
    }


    void SquareNode::forward(Tensor T, std::unordered_set<Tensor>& vis) {
        if(vis.find(T1) == vis.end()) T1->forward(vis);
        size_t sz = T->size();
        for(size_t i = 0; i < sz; i++) {
            T->datapointer->data[i] = T1->datapointer->data[i] * T1->datapointer->data[i];
        }
    } 

    void SumNode::forward(Tensor T, std::unordered_set<Tensor>& vis) {
        if(vis.find(T1) == vis.end()) T1->forward(vis);
        size_t sz = T1->size();
        T->datapointer->data[0] = 0.0f;
        for(size_t i = 0; i < sz; i++) {
            T->datapointer->data[0] += T1->datapointer->data[i];
        }
    }

    void NegNode::forward(Tensor T, std::unordered_set<Tensor>& vis) {
        if(vis.find(T1) == vis.end()) T1->forward(vis);
        size_t sz = T1->size();
        float* t = T->datapointer->data.data(), *t1 = T1->datapointer->data.data();
        std::fill(T->datapointer->data.begin(), T->datapointer->data.end(), 0.0f);
        cblas_saxpy(sz, -1, t1, 1, t, 1);
    }

    void ScalarAddNode::forward(Tensor T, std::unordered_set<Tensor>& vis) {
        if(vis.find(T1) == vis.end()) T1->forward(vis);
        size_t sz = T1->size();
        float* t = T->datapointer->data.data(), *t1 = T1->datapointer->data.data();
        for(size_t i = 0; i < sz; i++) {
            t[i] = t1[i] + C;
        }
    }

    void ScalarMulNode::forward(Tensor T, std::unordered_set<Tensor>& vis) {
        if(vis.find(T1) == vis.end()) T1->forward(vis);
        size_t sz = T1->size();
        float* t = T->datapointer->data.data(), *t1 = T1->datapointer->data.data();
        std::fill(T->datapointer->data.begin(), T->datapointer->data.end(), 0.0f);
        cblas_saxpy(sz, C, t1, 1, t, 1);
    }

    void SoftMaxNode::forward(Tensor T, std::unordered_set<Tensor>& vis) {
        if(vis.find(T1) == vis.end()) T1->forward(vis);
        size_t rows = T1->shape[0]; 
        size_t cols = T1->shape[1];
        float* t = T->datapointer->data.data();
        float* t1 = T1->datapointer->data.data();
        for(size_t i = 0; i < rows; i++) {
            float* in_row  = t1 + (i * cols), *out_row = t  + (i * cols);
            float m = in_row[0];
            for(size_t j = 1; j < cols; j++) {
                if (in_row[j] > m) m = in_row[j];
            }
            float denom = 0.0f;
            for(size_t j = 0; j < cols; j++) {
                out_row[j] = std::exp(in_row[j] - m);
                denom += out_row[j];
            }
            float inv = 1.0f / denom;
            for(size_t j = 0; j < cols; j++) {
                out_row[j] *= inv;
            }
        }
    }

    //backward methods
    void AddNode::backward(Tensor T) {
        size_t sz = T->size();
        if(T1->requires_grad) {
            cblas_saxpy(sz, 1.0f, T->gradpointer->data.data(), 1, T1->gradpointer->data.data(), 1);
        }
        if(T2->requires_grad) {
            cblas_saxpy(sz, 1.0f, T->gradpointer->data.data(), 1, T2->gradpointer->data.data(), 1);
        }
    }

    void MulNode::backward(Tensor T) {
        size_t sz = T->size();
        float *g = T->gradpointer->data.data(), *g1 = T1->gradpointer->data.data(), *g2 = T2->gradpointer->data.data();
        float *t1 = T1->datapointer->data.data(), *t2 = T2->datapointer->data.data();
        if(T1->requires_grad) for(size_t i = 0; i < sz; i++) g1[i] += t2[i] * g[i];
        if(T2->requires_grad) for(size_t i = 0; i < sz; i++) g2[i] += t1[i] * g[i];
    }

    void MatMulNode::backward(Tensor T) {
        size_t M = T1->shape[0];
        size_t K = T1->shape[1];
        size_t N = T2->shape[1];

        float* g = T->gradpointer->data.data();

        if(T1->requires_grad) {
            cblas_sgemm(
                CblasRowMajor,
                CblasNoTrans,   
                CblasTrans,     
                M,             
                K,             
                N,              
                1.0f,          
                g, N,           
                T2->datapointer->data.data(), N, 
                1.0f,          
                T1->gradpointer->data.data(), K 
            );
        }

        if(T2->requires_grad) {
            cblas_sgemm(
                CblasRowMajor,
                CblasTrans,     
                CblasNoTrans,   
                K,             
                N,             
                M,            
                1.0f,           
                T1->datapointer->data.data(), K, 
                g, N,          
                1.0f,           
                T2->gradpointer->data.data(), N  
            );
        }
    }

    void BroadCastNode::backward(Tensor T) {
        size_t sz = T1->size(), tile_sz = T2->size();
        float* out_grad = T->gradpointer->data.data();
        if (T1->requires_grad) {
            float* t1_grad = T1->gradpointer->data.data();
            for (size_t i = 0; i < sz; i++) {
                t1_grad[i] += out_grad[i];
            }
        }
        if (T2->requires_grad) {
            float* t2_grad = T2->gradpointer->data.data();
            for (size_t i = 0; i < sz; i++) {
                size_t j = i % tile_sz; 
                t2_grad[j] += out_grad[i];
            }
        }
    } 

    void ReLUNode::backward(Tensor T) {
        size_t sz = T->size();
        if(T1->requires_grad) {
            float *g = T->gradpointer->data.data(), *g1 = T1->gradpointer->data.data();
            float *t1 = T1->datapointer->data.data();
            for(size_t i = 0; i < sz; i++) g1[i] += (g[i]) * (t1[i] > 0 ? 1 : 0);
        }
    }

    void SumNode::backward(Tensor T) {
        size_t sz = T1->size();
        if (T1->requires_grad) {
            float grad_val = T->gradpointer->data[0]; 
            float *g1 = T1->gradpointer->data.data();
            for(size_t i = 0; i < sz; i++) {
                g1[i] += grad_val;
            }
        }
    }

    void SquareNode::backward(Tensor T) {
        size_t sz = T->size();
        if(T1->requires_grad) {
            float *g = T->gradpointer->data.data(), *g1 = T1->gradpointer->data.data();
            float *t1 = T1->datapointer->data.data();
            for(size_t i = 0; i < sz; i++) g1[i] += 2 * g[i] * t1[i];
        }
    }

    void LogNode::backward(Tensor T) {
        size_t sz = T->size();
        if(T1->requires_grad) {
            float *g = T->gradpointer->data.data(), *g1 = T1->gradpointer->data.data();
            float *t1 = T1->datapointer->data.data();
            for(size_t i = 0; i < sz; i++) {
                if(t1[i] <= 1e-8f) continue;
                g1[i] += g[i] / (t1[i]);
            }
        }
    }

    void SigmoidNode::backward(Tensor T) {
        size_t sz = T->size();
        if(T1->requires_grad) {
            float *g = T->gradpointer->data.data(), *g1 = T1->gradpointer->data.data();
            float *t = T->datapointer->data.data();
            for(size_t i = 0; i < sz; i++) {
                g1[i] += g[i] * t[i] * (1 - t[i]);
            }
        }
    }

    void NegNode::backward(Tensor T) {
        size_t sz = T->size();
        if(T1->requires_grad) {
            float *g = T->gradpointer->data.data(), *g1 = T1->gradpointer->data.data();
            cblas_saxpy(sz, -1, g, 1, g1, 1);
        }
    }

    void ScalarAddNode::backward(Tensor T) {
        size_t sz = T->size();
        if(T1->requires_grad) {
            float *g = T->gradpointer->data.data(), *g1 = T1->gradpointer->data.data();
            cblas_saxpy(sz, 1, g, 1, g1, 1);
        }
    }

    void ScalarMulNode::backward(Tensor T) {
        size_t sz = T->size();
        if(T1->requires_grad) {
            float *g = T->gradpointer->data.data(), *g1 = T1->gradpointer->data.data();
            cblas_saxpy(sz, C, g, 1, g1, 1);
        }
    }

    void SoftMaxNode::backward(Tensor T) {
        size_t rows = T1->shape[0];
        size_t cols = T1->shape[1];
        if(T1->requires_grad) {
            float *grad_out = T->gradpointer->data.data(), *out = T->datapointer->data.data(), 
            *grad_in  = T1->gradpointer->data.data(); 
            for (size_t i = 0; i < rows; i++) {
                float* g_out_row = grad_out + (i * cols);
                float* out_row   = out      + (i * cols);
                float* g_in_row  = grad_in  + (i * cols);
                float dot = cblas_sdot(cols, g_out_row, 1, out_row, 1);
                for (size_t j = 0; j < cols; j++) {
                    g_in_row[j] += out_row[j] * (g_out_row[j] - dot);
                }
            }
        }
    }

    //Addition overloadings
    Tensor operator+(Tensor T1, Tensor T2) {
        return add(T1, T2);
    }

    Tensor operator+(Tensor T1, float constant) {
        return scalar_add(T1, constant);
    }

    Tensor operator+(float constant, Tensor T1) {
        return scalar_add(T1, constant);
    }

    //Subtraction overloadings
    Tensor operator-(Tensor T1) {
        return neg(T1);
    }

    Tensor operator-(Tensor T1, Tensor T2) {
        return add(T1, neg(T2));
    }

    Tensor operator-(Tensor T1, float constant) {
        return scalar_add(T1, -constant);
    }

    Tensor operator-(float constant, Tensor T1) {
        return scalar_add(neg(T1), constant);
    }

    //Elementwise Multiplication overloadings

    Tensor operator*(Tensor T1, Tensor T2) {
        return mul(T1, T2);
    }

    Tensor operator*(Tensor T1, float constant) {
        return scalar_mul(T1, constant);
    }

    Tensor operator*(float constant, Tensor T1) {
        return scalar_mul(T1, constant);
    }

    //Division overloadings

    Tensor operator/(Tensor T1, float constant) {
        return scalar_mul(T1, 1 / constant);
    }

}

