#include "../../inc/Tensor.hpp"
#include "../../inc/Ops.hpp"
#include "../../inc/DataHolder.hpp"
#include "../../inc/Optim.hpp" 
#include <iostream>
#include <cmath>
#include <vector>
#include <iomanip>
#include <unordered_set>
#include <chrono>

int main() {
    // -----------------------------------------------------------------
    // Model Metadata Declaration Output
    // -----------------------------------------------------------------
    std::cout << "=======================================================================\n";
    std::cout << "AUTOGRAD ENGINE RUNTIME CONFIGURATION: DEEP 5-LAYER DNN (14 FEATURES)\n";
    std::cout << "=======================================================================\n";
    std::cout << "Network Structure   : Input(14) -> H1(64) -> H2(48) -> H3(32) -> H4(16) -> Out(1)\n";
    std::cout << "Bias Strategy       : Hybrid Approach:\n";
    std::cout << "                      - Layer 1: Integrated Bias Column Injection ({404, 14})\n";
    std::cout << "                      - Layers 2-5: Explicit Batch-Matched Parameter Tensors\n";
    std::cout << "Weight Matrices     : W1{14,64}, W2{64,48}, W3{48,32}, W4{32,16}, W5{16,1}\n";
    std::cout << "Train Bias Tensors  : b2{1,48}, b3{1,32}, b4{1,16}, b5{1,1}  [b1 absorbed into W1]\n";
    std::cout << "Test Bias Tensors   : b2{1,48}, b3{1,32}, b4{1,16}, b5{1,1}\n";
    std::cout << "Activation Rules    : All Hidden Layers Pack ReLUs; Final Mapping is Linear\n";
    std::cout << "Initialization Rules: W1-W4: He (Kaiming) | W5: Xavier | Biases: Zero Init\n";
    std::cout << "Optimization Policy : Adam Optimizer\n";
    std::cout << "  - Base Learning Rate (alpha) : 0.0030f\n";
    std::cout << "  - Moment Coefficients (beta1): 0.9000f | (beta2): 0.9990f\n";
    std::cout << "  - Weight Decay / L2 Regular  : 0.0600f\n";
    std::cout << "Execution Properties:\n";
    std::cout << "  - Total Training Epochs      : 500\n";
    std::cout << "  - Batch Processing Strategy  : Full Batch Gradient Descent\n";
    std::cout << "  - Training Samples (Rows)    : 404\n";
    std::cout << "  - Testing Samples (Rows)     : 102\n";
    std::cout << "  - Features per Sample        : 13 Raw Attributes + 1 Injected Bias Unit\n";
    std::cout << "Objective Function  : Mean Squared Error (MSE Loss)\n";
    std::cout << "=======================================================================\n\n";

    // Start Runtime Profiler
    auto execution_start_time = std::chrono::high_resolution_clock::now();

    // -----------------------------------------------------------------
    // 1. Load Raw Data
    // -----------------------------------------------------------------
    std::cout << "[Step 1] Loading CSV datasets...\n";
    torch::Tensor raw_train = torch::make_tensor("csv_files/train_housing.csv", {404, 14});
    torch::Tensor raw_test  = torch::make_tensor("csv_files/test_housing.csv", {102, 14});

    // -----------------------------------------------------------------
    // 2. Separate Features & Targets + Inject Bias Column (Total 14 Features)
    // -----------------------------------------------------------------
    std::cout << "[Step 2] Isolating features, targets, and adding bias via column injection...\n";
    torch::Tensor X_train = torch::zeros({404, 14});
    torch::Tensor Y_train = torch::zeros({404, 1});
    torch::Tensor X_test  = torch::zeros({102, 14});
    torch::Tensor Y_test  = torch::zeros({102, 1});

    for (size_t i = 0; i < 404; ++i) {
        for (size_t j = 0; j < 13; ++j) (*X_train->datapointer)[i * 14 + j] = (*raw_train->datapointer)[i * 14 + j];
        (*X_train->datapointer)[i * 14 + 13] = 1.0f;
        (*Y_train->datapointer)[i * 1 + 0]   = (*raw_train->datapointer)[i * 14 + 13];
    }
    for (size_t i = 0; i < 102; ++i) {
        for (size_t j = 0; j < 13; ++j) (*X_test->datapointer)[i * 14 + j] = (*raw_test->datapointer)[i * 14 + j];
        (*X_test->datapointer)[i * 14 + 13] = 1.0f;
        (*Y_test->datapointer)[i * 1 + 0]   = (*raw_test->datapointer)[i * 14 + 13];
    }

    // -----------------------------------------------------------------
    // 3. Online Z-Score Feature Standardization
    // -----------------------------------------------------------------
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
        for (size_t i = 0; i < 404; ++i) (*X_train->datapointer)[i * 14 + j] = ((*X_train->datapointer)[i * 14 + j] - means[j]) / stds[j];
        for (size_t i = 0; i < 102; ++i) (*X_test->datapointer)[i * 14 + j] = ((*X_test->datapointer)[i * 14 + j] - means[j]) / stds[j];
    }

    // -----------------------------------------------------------------
    // 4. Initialize Weight Matrices and Explicit Bias Tensors
    // -----------------------------------------------------------------
    std::cout << "[Step 4] Initializing explicit batch-matched weight and bias nodes...\n";
    auto adam_optimizer = std::make_shared<torch::Adam>(0.003f, 0.9f, 0.999f, 1e-8f, 0.06f); 
    
    torch::Tensor W1 = torch::make_tensor({14, 64}, adam_optimizer, torch::InitType::He, 0.0f);
    torch::Tensor W2 = torch::make_tensor({64, 48}, adam_optimizer, torch::InitType::He, 0.0f);
    torch::Tensor W3 = torch::make_tensor({48, 32}, adam_optimizer, torch::InitType::He, 0.0f);
    torch::Tensor W4 = torch::make_tensor({32, 16}, adam_optimizer, torch::InitType::He, 0.0f);
    torch::Tensor W5 = torch::make_tensor({16, 1},  adam_optimizer, torch::InitType::Xavier, 0.0f);
    
    torch::Tensor b2 = torch::make_tensor({1, 48}, adam_optimizer, torch::InitType::Constant, 0.0f);
    torch::Tensor b3 = torch::make_tensor({1, 32}, adam_optimizer, torch::InitType::Constant, 0.0f);
    torch::Tensor b4 = torch::make_tensor({1, 16}, adam_optimizer, torch::InitType::Constant, 0.0f);
    torch::Tensor b5 = torch::make_tensor({1, 1},  adam_optimizer, torch::InitType::Constant, 0.0f);

    W1->requires_grad = true; W2->requires_grad = true; W3->requires_grad = true; W4->requires_grad = true; W5->requires_grad = true;
    b2->requires_grad = true; b3->requires_grad = true; b4->requires_grad = true; b5->requires_grad = true;

    // -----------------------------------------------------------------
    // 5. Construct Dimension-Aligned Computation Graphs
    // -----------------------------------------------------------------
    std::cout << "[Step 5] Compiling deep dimension-matched computation graphs...\n";
    
    torch::Tensor Z1 = torch::matmul(X_train, W1);
    torch::Tensor A1 = torch::relu(Z1);
    torch::Tensor Z2 = torch::broadcast(torch::matmul(A1, W2), b2);
    torch::Tensor A2 = torch::relu(Z2);
    torch::Tensor Z3 = torch::broadcast(torch::matmul(A2, W3), b3);
    torch::Tensor A3 = torch::relu(Z3);
    torch::Tensor Z4 = torch::broadcast(torch::matmul(A3, W4), b4);
    torch::Tensor A4 = torch::relu(Z4);
    torch::Tensor Pred = torch::broadcast(torch::matmul(A4, W5), b5);

    torch::Tensor TotalLoss = torch::sum(torch::square(Pred - Y_train)) / 404.0f; 

    std::vector<torch::Tensor> train_topo;
    std::unordered_set<torch::Tensor> topo_vis;
    TotalLoss->topo_sort(topo_vis, train_topo);

    torch::Tensor Test_Z1 = torch::matmul(X_test, W1);
    torch::Tensor Test_A1 = torch::relu(Test_Z1);
    torch::Tensor Test_Z2 = torch::broadcast(torch::matmul(Test_A1, W2), b2);
    torch::Tensor Test_A2 = torch::relu(Test_Z2);
    torch::Tensor Test_Z3 = torch::broadcast(torch::matmul(Test_A2, W3), b3);
    torch::Tensor Test_A3 = torch::relu(Test_Z3);
    torch::Tensor Test_Z4 = torch::broadcast(torch::matmul(Test_A3, W4), b4);
    torch::Tensor Test_A4 = torch::relu(Test_Z4);
    torch::Tensor TestPred = torch::broadcast(torch::matmul(Test_A4, W5), b5);

    // 6. Execution Loop
    const size_t epochs = 500; 
    std::cout << "[Step 6] Beginning execution of training loop...\n\n";
    std::cout << std::setw(6) << "Epoch" << std::setw(18) << "Train Loss (MSE)" << std::setw(15) << "Test MSE" << std::setw(15) << "Test MAE" << std::setw(15) << "Test R2 Acc" << "\n";
    std::cout << "-----------------------------------------------------------------------\n";

    for (size_t epoch = 1; epoch <= epochs; ++epoch) {
        for (auto& node : train_topo) node->zero_grad();
        std::unordered_set<torch::Tensor> train_vis;
        TotalLoss->forward(train_vis);
        TotalLoss->set_grad_to_unity(); 
        for (auto it = train_topo.rbegin(); it != train_topo.rend(); ++it) (*it)->backward();

        W1->step(); W2->step(); W3->step(); W4->step(); W5->step();
        b2->step(); b3->step(); b4->step(); b5->step();
        
        if (epoch % 50 == 0 || epoch == 1) {
            std::unordered_set<torch::Tensor> test_vis;
            TestPred->forward(test_vis); 
            float test_mse = 0.0f, test_mae = 0.0f, test_y_sum = 0.0f;
            for (size_t i = 0; i < 102; ++i) test_y_sum += (*Y_test->datapointer)[i];
            float test_y_mean = test_y_sum / 102.0f;
            float total_sum_sq = 0.0f, res_sum_sq = 0.0f; 
            for (size_t i = 0; i < 102; ++i) {
                float err = (*TestPred->datapointer)[i] - (*Y_test->datapointer)[i];
                test_mse += err * err;
                test_mae += std::abs(err);
                res_sum_sq += err * err;
                float mean_diff = (*Y_test->datapointer)[i] - test_y_mean;
                total_sum_sq += mean_diff * mean_diff;
            }
            std::cout << std::setw(6) << epoch << std::setw(18) << std::fixed << std::setprecision(4) << (*TotalLoss->datapointer)[0]
                      << std::setw(15) << (test_mse/102.0f) << std::setw(15) << (test_mae/102.0f) << std::setw(15) << (1.0f - (res_sum_sq / total_sum_sq)) << "\n";
        }
    } 

    std::cout << "-----------------------------------------------------------------------\n";
    std::cout << "Model training execution completed successfully using 5-Layer Architecture!\n";

    // Final Test Evaluation
    std::cout << "\n==============================================================\n";
    std::cout << "ID\t\tTrue Price\tPredicted Price\t\tError\n";
    std::cout << "==============================================================\n";
    std::unordered_set<torch::Tensor> final_test_vis;
    TestPred->forward(final_test_vis); 
    for (size_t i = 0; i < 102; ++i) {
        std::cout << "[" << i << "]\t\t" << std::fixed << std::setprecision(2) << (*Y_test->datapointer)[i] << "\t\t" 
                  << (*TestPred->datapointer)[i] << "\t\t" << std::abs((*Y_test->datapointer)[i] - (*TestPred->datapointer)[i]) << "\n";
    }
    std::cout << "==============================================================\n";

    auto execution_end_time = std::chrono::high_resolution_clock::now();
    std::cout << "\n[TIMING DIAGNOSTIC] Complete System Execution Time: " << std::chrono::duration_cast<std::chrono::milliseconds>(execution_end_time - execution_start_time).count() << " ms\n";
    std::cout << "=======================================================================\n";
    return 0;
}