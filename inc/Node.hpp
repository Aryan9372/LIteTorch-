#pragma once
#include "Tensor.hpp"
#include <vector>
#include <unordered_set>
namespace torch {
    
    //Abstract class that is inherited by BinaryNode and UnaryNode
    class Node {
        public:
            virtual ~Node() = default;
            virtual void backward(const Tensor grad_output) = 0;
            virtual void forward(const Tensor T, std::unordered_set<Tensor>& vis) = 0;
            virtual void topo_sort(std::unordered_set<Tensor>& vis, std::vector<Tensor>& topo_sort_array) = 0;
    };

    class BinaryNode : public Node {
        protected:
            Tensor T1;
            Tensor T2;
        public:
            BinaryNode(Tensor T1, Tensor T2): T1(T1), T2(T2) {}
            Tensor get_T1() const { return T1; }
            Tensor get_T2() const { return T2; }
            void topo_sort(std::unordered_set<Tensor>& vis, std::vector<Tensor>& topo_sort_array) override;
    };

    class UnaryNode : public Node {
        protected:
            Tensor T1;
        public:
            UnaryNode(Tensor T1): T1(T1), Node() {}
            Tensor get_T1() const { return T1; }
            void topo_sort(std::unordered_set<Tensor>& vis, std::vector<Tensor>& topo_sort_array) override;
    };
    
}

