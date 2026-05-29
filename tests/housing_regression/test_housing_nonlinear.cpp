#include "../inc/Tensor.hpp"
#include "../inc/Ops.hpp"
#include "../inc/DataHolder.hpp"
#include "../inc/Optim.hpp" 
#include <iostream>
#include <cmath>
#include <vector>
#include <iomanip>
#include <unordered_set>
#include <chrono>

int main() {
    std::cin.tie(0);
    std::cout.tie(0);
    std::ios_base::sync_with_stdio(0);
    std::cout << "=======================================================================\n";
    std::cout << "AUTOGRAD ENGINE RUNTIME CONFIGURATION: SIMPLE NON-LINEAR NETWORK\n";
    std::cout << "=======================================================================\n";
    std::cout << "Network Structure   : Input (14) -> Hidden Layer (32) [w/ ReLU] -> Output (1)\n";
    std::cout << "Bias Strategy       : Integrated Bias Column Injection (X_train augmented to 14 columns)\n";
    std::cout << "Weight Matrix (W1)  : Dim {14, 32} (Row index 13 acts as Layer 1 Bias Vector)\n";
    std::cout << "Weight Matrix (W2)  : Dim {32,  1} (Output neuron maps directly from linear accumulation)\n";
    std::cout << "Initialization Rules: W1: He (Kaiming) | W2: Xavier Normalized\n";
    std::cout << "Optimization Policy : Adam Optimizer\n";
    std::cout << "  - Base Learning Rate (alpha) : 0.0100f\n";
    std::cout << "  - Moment Coefficients (beta1): 0.9000f | (beta2): 0.9990f\n";
    std::cout << "  - Weight Decay / L2 Regular  : 0.0200f\n";
    std::cout << "Execution Properties:\n";
    std::cout << "  - Total Training Epochs      : 400\n";
    std::cout << "  - Batch Processing Strategy  : Full Batch Gradient Descent\n";
    std::cout << "  - Training Samples (Rows)    : 404\n";
    std::cout << "  - Testing Samples (Rows)     : 102\n";
    std::cout << "  - Features per Sample        : 13 Raw Attributes + 1 Injected Bias Unit\n";
    std::cout << "Objective Function  : Mean Squared Error (MSE Loss)\n";
    std::cout << "=======================================================================\n\n";

    auto execution_start_time = std::chrono::high_resolution_clock::now();

    std::cout << "[Step 1] Loading CSV datasets...\n";
    torch::Tensor raw_train = torch::make_tensor("csv_files/train_housing.csv", {404, 14});
    torch::Tensor raw_test  = torch::make_tensor("csv_files/test_housing.csv", {102, 14});

    std::cout << "[Step 2] Isolating features, targets, and adding bias via column injection...\n";
    torch::Tensor X_train = torch::zeros({404, 14});
    torch::Tensor Y_train = torch::zeros({404, 1});
    torch::Tensor X_test  = torch::zeros({102, 14});
    torch::Tensor Y_test  = torch::zeros({102, 1});

    for (size_t i = 0; i < 404; ++i) {
        for (size_t j = 0; j < 13; ++j) {
            (*X_train->datapointer)[i * 14 + j] = (*raw_train->datapointer)[i * 14 + j];
        }
        (*X_train->datapointer)[i * 14 + 13] = 1.0f; 
        (*Y_train->datapointer)[i * 1 + 0]   = (*raw_train->datapointer)[i * 14 + 13];
    }

    for (size_t i = 0; i < 102; ++i) {
        for (size_t j = 0; j < 13; ++j) {
            (*X_test->datapointer)[i * 14 + j] = (*raw_test->datapointer)[i * 14 + j];
        }
        (*X_test->datapointer)[i * 14 + 13] = 1.0f; 
        (*Y_test->datapointer)[i * 1 + 0]   = (*raw_test->datapointer)[i * 14 + 13];
    }

    std::cout << "[Step 3] Running online Z-score normalization...\n";
    std::vector<float> means(13, 0.0f);
    std::vector<float> stds(13, 0.0f);

    for (size_t j = 0; j < 13; ++j) {
        float sum = 0.0f;
        for (size_t i = 0; i < 404; ++i) sum += (*X_train->datapointer)[i * 14 + j];
        means[j] = sum / 404.0f;
    }

    for (size_t j = 0; j < 13; ++j) {
        float var_sum = 0.0f;
        for (size_t i = 0; i < 404; ++i) {
            float diff = (*X_train->datapointer)[i * 14 + j] - means[j];
            var_sum += diff * diff;
        }
        stds[j] = std::sqrt(var_sum / 404.0f);
        if (stds[j] == 0.0f) stds[j] = 1.0f;
    }

    for (size_t j = 0; j < 13; ++j) {
        for (size_t i = 0; i < 404; ++i) {
            (*X_train->datapointer)[i * 14 + j] = ((*X_train->datapointer)[i * 14 + j] - means[j]) / stds[j];
        }
        for (size_t i = 0; i < 102; ++i) {
            (*X_test->datapointer)[i * 14 + j] = ((*X_test->datapointer)[i * 14 + j] - means[j]) / stds[j];
        }
    }

    std::cout << "[Step 4] Initializing 2-Layer Network parameters...\n";
    auto adam_optimizer = std::make_shared<torch::Adam>(0.01f, 0.9f, 0.999f, 1e-8f, 0.02f); 
    torch::Tensor W1 = torch::make_tensor({14, 32}, adam_optimizer, torch::InitType::He, 0.0f);
    torch::Tensor W2 = torch::make_tensor({32, 1},  adam_optimizer, torch::InitType::Xavier, 0.0f);
    W1->requires_grad = true;
    W2->requires_grad = true;

    std::cout << "[Step 5] Compiling computation graphs...\n";
    torch::Tensor Z1 = torch::matmul(X_train, W1);
    torch::Tensor A1 = torch::relu(Z1);             
    torch::Tensor Pred = torch::matmul(A1, W2);

    torch::Tensor Diff      = Pred - Y_train;
    torch::Tensor SqDiff    = torch::square(Diff);
    torch::Tensor TotalLoss = torch::sum(SqDiff) / 404.0f; 

    std::vector<torch::Tensor> train_topo;
    std::unordered_set<torch::Tensor> topo_vis;
    TotalLoss->topo_sort(topo_vis, train_topo);

    torch::Tensor Test_Z1 = torch::matmul(X_test, W1);
    torch::Tensor Test_A1 = torch::relu(Test_Z1);   
    torch::Tensor TestPred = torch::matmul(Test_A1, W2);

    const size_t epochs = 400; 
    std::cout << "[Step 6] Beginning execution of training loop...\n\n";
    
    std::cout << std::setw(6)  << "Epoch" 
              << std::setw(18) << "Train Loss (MSE)" 
              << std::setw(15) << "Test MSE" 
              << std::setw(15) << "Test MAE"
              << std::setw(15) << "Test R2 Acc" << "\n";
    std::cout << "-----------------------------------------------------------------------\n";

    for (size_t epoch = 1; epoch <= epochs; ++epoch) {
        for (auto& node : train_topo) {
            node->zero_grad();
        }

        std::unordered_set<torch::Tensor> train_vis;
        TotalLoss->forward(train_vis);
        TotalLoss->set_grad_to_unity(); 

        for (auto it = train_topo.rbegin(); it != train_topo.rend(); ++it) {
            (*it)->backward();
        }

        W1->step();
        W2->step();

        if (epoch % 50 == 0 || epoch == 1) {
            std::unordered_set<torch::Tensor> test_vis;
            TestPred->forward(test_vis); 
            
            float test_mse = 0.0f;
            float test_mae = 0.0f;
            float test_y_sum = 0.0f;
            
            for (size_t i = 0; i < 102; ++i) {
                test_y_sum += (*Y_test->datapointer)[i];
            }
            float test_y_mean = test_y_sum / 102.0f;
            float total_sum_of_squares = 0.0f; 
            float residual_sum_of_squares = 0.0f; 

            for (size_t i = 0; i < 102; ++i) {
                float true_val = (*Y_test->datapointer)[i];
                float pred_val = (*TestPred->datapointer)[i];
                float err = pred_val - true_val;
                
                test_mse += err * err;
                test_mae += std::abs(err);
                residual_sum_of_squares += err * err;
                
                float mean_diff = true_val - test_y_mean;
                total_sum_of_squares += mean_diff * mean_diff;
            }
            
            test_mse /= 102.0f;
            test_mae /= 102.0f;
            float test_r2 = 1.0f - (residual_sum_of_squares / total_sum_of_squares);
            float current_train_loss = (*TotalLoss->datapointer)[0];

            std::cout << std::setw(6)  << epoch 
                      << std::setw(18) << std::fixed << std::setprecision(4) << current_train_loss
                      << std::setw(15) << test_mse
                      << std::setw(15) << test_mae 
                      << std::setw(15) << test_r2 << "\n";
        }
    } 

    std::cout << "-----------------------------------------------------------------------\n";
    std::cout << "Model training execution completed successfully using 2-Layer Architecture!\n";

    std::cout << "\n==============================================================\n";
    std::cout << "ID\t\tTrue Price\tPredicted Price\t\tError\n";
    std::cout << "==============================================================\n";

    std::unordered_set<torch::Tensor> final_test_vis;
    TestPred->forward(final_test_vis); 
    size_t num_test_rows = X_test->shape[0]; 

    for (size_t i = 0; i < num_test_rows; ++i) {
        float true_val = (*Y_test->datapointer)[i];
        float pred_val = (*TestPred->datapointer)[i];
        float error    = std::abs(true_val - pred_val);

        std::cout << "[" << i << "]\t\t" 
                  << std::fixed << std::setprecision(2)
                  << true_val << "\t\t" 
                  << pred_val << "\t\t" 
                  << error << "\n";
    }
    std::cout << "==============================================================\n";

    auto execution_end_time = std::chrono::high_resolution_clock::now();
    auto total_duration = std::chrono::duration_cast<std::chrono::milliseconds>(execution_end_time - execution_start_time).count();
    std::cout << "\n[TIMING DIAGNOSTIC] Complete System Execution Time: " << total_duration << " ms\n";
    std::cout << "=======================================================================\n";

    return 0;
}