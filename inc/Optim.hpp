#pragma once
#include <vector>
#include <memory>
#include "DataHolder.hpp"

namespace torch {

    class Optimizer : public std::enable_shared_from_this<Optimizer> {
        public:
            virtual ~Optimizer() = default; 
            virtual void step(std::shared_ptr<DataHolder>& data, std::shared_ptr<DataHolder>& grad) = 0;
            virtual Optimizer* clone() = 0;
    };

    class SGD : public Optimizer {
        public:
            float lr, l2_reg, l2_reg_config;
            SGD(float learning_rate=0.01f, float l2_regularization=0.0f): lr(learning_rate), l2_reg(l2_regularization), l2_reg_config(l2_regularization > 0.0f) {} 
            void step(std::shared_ptr<DataHolder>& data, std::shared_ptr<DataHolder>& grad) override;
            SGD* clone() override;
    };
    
    class Adam : public Optimizer {
        public:
            float alpha,beta1,beta2,epsilon,l2_reg, l2_reg_config;
            float beta1t, beta2t;
            int t;
            std::shared_ptr<DataHolder> m,v;
            Adam(float alpha = 0.001f, float beta1 = 0.9f, float beta2 = 0.999f, float epsilon = 1e-8f, float l2_reg=0.0f);
            void step(std::shared_ptr<DataHolder>&data, std::shared_ptr<DataHolder>& grad) override;
            Adam* clone() override;
    };
}

