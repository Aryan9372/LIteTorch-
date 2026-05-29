#include "../inc/Optim.hpp"
#include "../inc/DataHolder.hpp"
#include <algorithm>
#include <stdexcept>
#include <cmath>
#include "C:/OpenBLAS/include/cblas.h"

namespace torch {
    void SGD::step(std::shared_ptr<DataHolder>& dataptr, std::shared_ptr<DataHolder>& gradptr) {
        if(dataptr->data.size() != gradptr->data.size()) { 
            throw std::runtime_error("data and gradient sizes are not equal");
        }
        size_t sz = dataptr->data.size();
        float *Data = dataptr->data.data(), *Grad = gradptr->data.data();
        if(l2_reg_config) cblas_saxpy(sz, l2_reg, Data, 1, Grad, 1);
        cblas_saxpy(sz, -lr, Grad, 1, Data, 1);
    }

    SGD* SGD::clone() {
        return new SGD(*this);
    }

    Adam::Adam(float alpha, float beta1, float beta2, float epsilon, float l2_regularization) 
    : alpha(alpha), beta1(beta1), beta2(beta2), epsilon(epsilon), t(1), l2_reg(l2_regularization), 
        l2_reg_config(l2_regularization > 0.0f), beta1t(1.0f), beta2t(1.0f) {}

    void Adam::step(std::shared_ptr<DataHolder>&dataptr, std::shared_ptr<DataHolder>& gradptr) {
        if(dataptr->data.size() != gradptr->data.size()) { 
            throw std::runtime_error("data and gradient sizes are not equal");
        }

        if(!m || !v) {
            m = std::make_shared<DataHolder> (std::vector<size_t> {dataptr->data.size(),1}, InitType::Zero);
            v = std::make_shared<DataHolder> (std::vector<size_t> {dataptr->data.size(),1}, InitType::Zero);
        }

        size_t sz = dataptr->data.size();
        
        beta1t *= beta1; beta2t *= beta2;
        float* M = m->data.data(), *V = v->data.data(), *Grad = gradptr->data.data(), *Data = dataptr->data.data();

        for(size_t i = 0; i < sz; i++) {
            M[i] = beta1 * M[i] + (1 - beta1) * Grad[i];
            V[i] = beta2 * V[i] + (1 - beta2) * Grad[i] * Grad[i];
            float mcap = M[i] / (1 - beta1t);
            float vcap = V[i] / (1 - beta2t);
            Data[i] -= alpha * mcap / (epsilon + sqrt(vcap));
        }

        if (l2_reg_config) {
            float scale_factor = 1.0f - alpha * l2_reg;
            cblas_sscal(sz, scale_factor, Data, 1);
        }
        t++;
    }

    Adam* Adam::clone() {
        auto output = new Adam(*this);
        output->m = nullptr;
        output->v = nullptr;
        return output;
    }
}
