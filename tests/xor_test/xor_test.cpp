#include "../../inc/Tensor.hpp"
#include "../../inc/Ops.hpp"
#include "../../inc/Optim.hpp"
#include <iostream>
#include <vector>
#include <algorithm>

using namespace torch;

int main() {
    std::cout << "here" << std::endl;
    // 1. Data Setup (XOR inputs and expected outputs)
    std::vector<float> x_data = {0, 0, 0, 1, 1, 0, 1, 1};
    std::vector<float> y_data = {0, 1, 1, 0};
    Tensor X = make_tensor(x_data, {4, 2});
    Tensor Y = make_tensor(y_data, {4, 1});

    // 2. Network Initialization
    auto opt = std::make_shared<Adam>(0.1f);
    Tensor W1 = make_tensor({2, 4}, opt, InitType::Xavier);
    Tensor B1 = make_tensor({4, 4}, opt, InitType::Constant, 0.0f);
    Tensor W2 = make_tensor({4, 1}, opt, InitType::Xavier);
    Tensor B2 = make_tensor({4, 1}, opt, InitType::Constant, 0.0f);

    std::cout << "here" << std::endl;

    Tensor A1 = sigmoid(add(matmul(X, W1), B1));
    Tensor Pred = sigmoid(add(matmul(A1, W2), B2));

    // Loss: Simplified Mean Squared Error approximation
    Tensor Loss = sum(square(add(Pred, neg(Y))));
    // 3. Training Loop
    for (int epoch = 0; epoch < 20; ++epoch) {
        
        // Backward pass
        std::unordered_set<Tensor> vis;
        Loss->forward(vis);
        Loss->set_grad_to_unity();
        
        auto topo = get_topo_sort(Loss);
        std::reverse(topo.begin(), topo.end());
        for(auto& t : topo) {
            t->backward();
        }

        // Optimize
        W1->step(); B1->step(); W2->step(); B2->step();
        
        // Zero gradients
        for(auto& t : topo) {
            t->zero_grad();
        }
        
        std::cout << "==================================================\n";
        std::cout << "Epoch " << epoch << " | Loss: " << Loss->datapointer->data[0] << "\n";
        std::cout << "--------------------------------------------------\n";
        int correct = 0;
        for (size_t i = 0; i < 4; ++i) {
            float pred_val = Pred->datapointer->data[i];
            float target_val = y_data[i];
            int pred_class = (pred_val >= 0.5f) ? 1 : 0;
            int target_class = (int)target_val;
            if (pred_class == target_class) {
                correct++;
            }
            std::cout << "  Input: [" << x_data[i * 2] << ", " << x_data[i * 2 + 1] 
                        << "] -> Pred: " << pred_val << " (Class " << pred_class 
                        << ") | Target: " << target_class << "\n";
        }
        float accuracy = (static_cast<float>(correct) / 4.0f) * 100.0f;
        std::cout << "--------------------------------------------------\n";
        std::cout << "Accuracy: " << accuracy << "%\n";
        std::cout << "==================================================\n\n";
    }

    return 0;
}