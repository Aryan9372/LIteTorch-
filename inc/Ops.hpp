#pragma once
#include "Tensor.hpp"
#include "Node.hpp"

namespace torch {

    Tensor add(Tensor T1, Tensor T2);
    Tensor mul(Tensor T1, Tensor T2);
    Tensor matmul(Tensor T1, Tensor T2);
    Tensor broadcast(Tensor T1, Tensor T2);
    Tensor relu(Tensor T1);
    Tensor sum(Tensor T1);
    Tensor square(Tensor T1);
    Tensor log(Tensor T1);
    Tensor sigmoid(Tensor T1);
    Tensor neg(Tensor T1);
    Tensor scalar_mul(Tensor T1, float constant);
    Tensor scalar_add(Tensor T1, float constant);
    Tensor softmax(Tensor T1);

    class AddNode : public BinaryNode {
        public:
            AddNode(Tensor T1, Tensor T2): BinaryNode(T1, T2) {}
            void forward(Tensor T, std::unordered_set<Tensor>& vis) override;
            void backward(Tensor T) override;
    };

    class MulNode : public BinaryNode {
        public:
            MulNode(Tensor T1, Tensor T2): BinaryNode(T1, T2) {}
            void forward(Tensor T, std::unordered_set<Tensor>& vis) override;
            void backward(Tensor T) override;
    };

    class MatMulNode : public BinaryNode {
        public:
            MatMulNode(Tensor T1, Tensor T2): BinaryNode(T1, T2) {}
            void forward(Tensor T, std::unordered_set<Tensor>& vis) override;
            void backward(Tensor T) override;
    };

    class BroadCastNode : public BinaryNode {
        //T2 is the tiling tensor
        public:
            BroadCastNode(Tensor T1, Tensor T2): BinaryNode(T1, T2) {}
            void forward(Tensor T, std::unordered_set<Tensor>& vis) override;
            void backward(Tensor T) override;
    };

    class ReLUNode : public UnaryNode {
        public:
            ReLUNode(Tensor T1): UnaryNode(T1) {}
            void forward(Tensor T, std::unordered_set<Tensor>& vis) override;
            void backward(Tensor T) override;
    };

    class SumNode : public UnaryNode {
        public:
            SumNode(Tensor T1): UnaryNode(T1) {}
            void forward(Tensor T, std::unordered_set<Tensor>& vis) override;
            void backward(Tensor T) override;
    };

    class SquareNode : public UnaryNode {
        public:
            SquareNode(Tensor T1): UnaryNode(T1) {}
            void forward(Tensor T, std::unordered_set<Tensor>& vis) override;
            void backward(Tensor T) override;
    };

    class LogNode : public UnaryNode {
        public:
            LogNode(Tensor T1): UnaryNode(T1) {}
            void forward(Tensor T, std::unordered_set<Tensor>& vis) override;
            void backward(Tensor T) override;
    };

    class SigmoidNode : public UnaryNode {
        public:
            SigmoidNode(Tensor T1): UnaryNode(T1) {}
            void forward(Tensor T, std::unordered_set<Tensor>& vis) override;
            void backward(Tensor T) override;
    };
    
    class NegNode : public UnaryNode {
        public:
            NegNode(Tensor T1): UnaryNode(T1) {}
            void forward(Tensor T, std::unordered_set<Tensor>& vis) override;
            void backward(Tensor T) override;
    };

    class ScalarMulNode : public UnaryNode {
        public:
            float C;
            ScalarMulNode(Tensor T1, float constant): UnaryNode(T1), C(constant) {}
            void forward(Tensor T, std::unordered_set<Tensor>& vis) override;
            void backward(Tensor T) override;
    };

    class ScalarAddNode : public UnaryNode {
        public:
            float C;
            ScalarAddNode(Tensor T1, float constant): UnaryNode(T1), C(constant) {}
            void forward(Tensor T, std::unordered_set<Tensor>& vis) override;
            void backward(Tensor T) override;
    };

    class SoftMaxNode : public UnaryNode {
        public:
            SoftMaxNode(Tensor T1): UnaryNode(T1) {};
            void forward(Tensor T, std::unordered_set<Tensor>& vis) override;
            void backward(Tensor T) override;
    };



    //operator overloadings
    // Addition
    Tensor operator+(Tensor T1, Tensor T2);
    Tensor operator+(Tensor T1, float constant);
    Tensor operator+(float constant, Tensor T1);

    // Subtraction
    Tensor operator-(Tensor T1); // Unary
    Tensor operator-(Tensor T1, Tensor T2);
    Tensor operator-(Tensor T1, float constant);
    Tensor operator-(float constant, Tensor T1);

    // Elementwise Multiplication
    Tensor operator*(Tensor T1, Tensor T2);
    Tensor operator*(Tensor T1, float constant);
    Tensor operator*(float constant, Tensor T1);

    //Division 
    Tensor operator/(Tensor T1, float constant);
}
