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
#include <algorithm>
#include <cstring>
#include <random>
#include <numeric>

int main() {
    // =====================================================================
    // Runtime Configuration Banner
    // =====================================================================
    std::cout << "=======================================================================\n";
    std::cout << "AUTOGRAD ENGINE RUNTIME CONFIGURATION: SOFTMAX + CCE DNN\n";
    std::cout << "=======================================================================\n";
    std::cout << "Network Structure   : Input(784) -> H1(256) -> H2(128)\n";
    std::cout << "                      -> H3(64) -> H4(32) -> Softmax(10)\n";
    std::cout << "Bias Strategy       : Fully Explicit Broadcast Bias Architecture\n";
    std::cout << "Weight Matrices     : W1{784,256}, W2{256,128}, W3{128,64}\n";
    std::cout << "                      W4{64,32}, W5{32,10}\n";
    std::cout << "Bias Tensors        : b1{1,256}, b2{1,128}, b3{1,64}\n";
    std::cout << "                      b4{1,32}, b5{1,10}\n";
    std::cout << "Activation Rules    : Hidden Layers use ReLU\n";
    std::cout << "Final Activation    : Stable Row-Wise Softmax\n";
    std::cout << "Objective Function  : Categorical Cross Entropy\n";
    std::cout << "Initialization Rules: W1-W4 -> He Initialization\n";
    std::cout << "                      W5 -> Xavier Initialization\n";
    std::cout << "                      Biases -> Zero Initialization\n";
    std::cout << "Optimization Policy : AdamW Optimizer\n";
    std::cout << "  - Learning Rate        : 0.00075f\n";
    std::cout << "  - Beta1                : 0.9000f\n";
    std::cout << "  - Beta2                : 0.9990f\n";
    std::cout << "  - Epsilon              : 1e-8f\n";
    std::cout << "  - Weight Decay         : 0.0001f\n";
    std::cout << "Execution Properties:\n";
    std::cout << "  - Epoch Count          : 25\n";
    std::cout << "  - Mini Batch Size      : 128\n";
    std::cout << "  - Training Samples     : 60000\n";
    std::cout << "  - Testing Samples      : 10000\n";
    std::cout << "  - Input Features       : 784\n";
    std::cout << "=======================================================================\n\n";

    auto execution_start = std::chrono::high_resolution_clock::now();

    // =====================================================================
    // 1. Dataset Loading
    // =====================================================================
    std::cout << "[Step 1] Loading CSV datasets...\n";
    torch::Tensor raw_train = torch::make_tensor("csv_files/mnist_train.csv", {60000, 785});
    torch::Tensor raw_test = torch::make_tensor("csv_files/mnist_test.csv", {10000, 785});

    // =====================================================================
    // 2. Feature Extraction + One Hot Targets
    // =====================================================================
    std::cout << "[Step 2] Extracting features and one-hot targets...\n";
    torch::Tensor full_X_train = torch::zeros({60000, 784});
    torch::Tensor full_Y_train = torch::zeros({60000, 10});
    torch::Tensor X_test = torch::zeros({10000, 784});
    std::vector<int> test_labels(10000);

    // ---------------------------------------------------------------------
    // Training Set
    // ---------------------------------------------------------------------
    for(size_t i = 0; i < 60000; i++) {
        int label = static_cast<int>((*raw_train->datapointer)[i * 785]);
        (*full_Y_train->datapointer)[i * 10 + label] = 1.0f;
        for(size_t j = 0; j < 784; j++) {
            (*full_X_train->datapointer)[i * 784 + j] = (*raw_train->datapointer)[i * 785 + j + 1] / 255.0f;
        }
    }

    // ---------------------------------------------------------------------
    // Test Set
    // ---------------------------------------------------------------------
    for(size_t i = 0; i < 10000; i++) {
        int label = static_cast<int>((*raw_test->datapointer)[i * 785]);
        test_labels[i] = label;
        for(size_t j = 0; j < 784; j++) {
            (*X_test->datapointer)[i * 784 + j] = (*raw_test->datapointer)[i * 785 + j + 1] / 255.0f;
        }
    }

    // =====================================================================
    // 3. Optimizer Initialization
    // =====================================================================
    std::cout << "[Step 3] Initializing optimizers and trainable parameters...\n";
    auto weight_optimizer = std::make_shared<torch::Adam>(0.00075f, 0.9f, 0.999f, 1e-8f, 0.0001f);
    auto bias_optimizer = std::make_shared<torch::Adam>(0.00075f, 0.9f, 0.999f, 1e-8f, 0.0f);

    // =====================================================================
    // 4. Parameter Initialization
    // =====================================================================
    torch::Tensor W1 = torch::make_tensor({784, 256}, weight_optimizer, torch::InitType::He, 0.0f);
    torch::Tensor W2 = torch::make_tensor({256, 128}, weight_optimizer, torch::InitType::He, 0.0f);
    torch::Tensor W3 = torch::make_tensor({128, 64}, weight_optimizer, torch::InitType::He, 0.0f);
    torch::Tensor W4 = torch::make_tensor({64, 32}, weight_optimizer, torch::InitType::He, 0.0f);
    torch::Tensor W5 = torch::make_tensor({32, 10}, weight_optimizer, torch::InitType::Xavier, 0.0f);

    // ---------------------------------------------------------------------
    // Explicit Bias Tensors
    // ---------------------------------------------------------------------
    torch::Tensor b1 = torch::make_tensor({1, 256}, bias_optimizer, torch::InitType::Constant, 0.0f);
    torch::Tensor b2 = torch::make_tensor({1, 128}, bias_optimizer, torch::InitType::Constant, 0.0f);
    torch::Tensor b3 = torch::make_tensor({1, 64}, bias_optimizer, torch::InitType::Constant, 0.0f);
    torch::Tensor b4 = torch::make_tensor({1, 32}, bias_optimizer, torch::InitType::Constant, 0.0f);
    torch::Tensor b5 = torch::make_tensor({1, 10}, bias_optimizer, torch::InitType::Constant, 0.0f);

    // ---------------------------------------------------------------------
    // Enable Gradient Tracking for Autograd
    // ---------------------------------------------------------------------
    W1->requires_grad = true; W2->requires_grad = true; W3->requires_grad = true; W4->requires_grad = true; W5->requires_grad = true;
    b1->requires_grad = true; b2->requires_grad = true; b3->requires_grad = true; b4->requires_grad = true; b5->requires_grad = true;

    // =====================================================================
    // 5. Training Graph Construction
    // =====================================================================
    std::cout << "[Step 4] Constructing training computation graph...\n";
    const size_t BATCH_SIZE = 128;
    const size_t NUM_BATCHES = 60000 / BATCH_SIZE;

    torch::Tensor X_train = torch::zeros({BATCH_SIZE, 784});
    torch::Tensor Y_train = torch::zeros({BATCH_SIZE, 10});

    // ---------------------------------------------------------------------
    // Layer 1
    // ---------------------------------------------------------------------
    torch::Tensor Z1 = torch::broadcast(torch::matmul(X_train, W1), b1);
    torch::Tensor A1 = torch::relu(Z1);

    // ---------------------------------------------------------------------
    // Layer 2
    // ---------------------------------------------------------------------
    torch::Tensor Z2 = torch::broadcast(torch::matmul(A1, W2), b2);
    torch::Tensor A2 = torch::relu(Z2);

    // ---------------------------------------------------------------------
    // Layer 3
    // ---------------------------------------------------------------------
    torch::Tensor Z3 = torch::broadcast(torch::matmul(A2, W3), b3);
    torch::Tensor A3 = torch::relu(Z3);

    // ---------------------------------------------------------------------
    // Layer 4
    // ---------------------------------------------------------------------
    torch::Tensor Z4 = torch::broadcast(torch::matmul(A3, W4), b4);
    torch::Tensor A4 = torch::relu(Z4);

    // ---------------------------------------------------------------------
    // Output Layer
    // ---------------------------------------------------------------------
    torch::Tensor Logits = torch::broadcast(torch::matmul(A4, W5), b5);

    // ---------------------------------------------------------------------
    // Stable Softmax
    // ---------------------------------------------------------------------
    torch::Tensor Pred = torch::softmax(Logits);

    // ---------------------------------------------------------------------
    // Stable Cross Entropy
    // ---------------------------------------------------------------------
    torch::Tensor SafePred = torch::scalar_add(Pred, 1e-8f);
    torch::Tensor LogPred = torch::log(SafePred);
    torch::Tensor WeightedLog = torch::mul(Y_train, LogPred);
    torch::Tensor Loss = torch::neg(torch::sum(WeightedLog)) / static_cast<float>(BATCH_SIZE);

    // =====================================================================
    // 6. Topological Sort
    // =====================================================================
    std::vector<torch::Tensor> topo;
    std::unordered_set<torch::Tensor> topo_vis;
    Loss->topo_sort(topo_vis, topo);

    // =====================================================================
    // 7. Evaluation Graph
    // =====================================================================
    std::cout << "[Step 5] Constructing evaluation graph...\n";
    torch::Tensor TZ1 = torch::broadcast(torch::matmul(X_test, W1), b1);
    torch::Tensor TA1 = torch::relu(TZ1);
    torch::Tensor TZ2 = torch::broadcast(torch::matmul(TA1, W2), b2);
    torch::Tensor TA2 = torch::relu(TZ2);
    torch::Tensor TZ3 = torch::broadcast(torch::matmul(TA2, W3), b3);
    torch::Tensor TA3 = torch::relu(TZ3);
    torch::Tensor TZ4 = torch::broadcast(torch::matmul(TA3, W4), b4);
    torch::Tensor TA4 = torch::relu(TZ4);
    torch::Tensor TestLogits = torch::broadcast(torch::matmul(TA4, W5), b5);
    torch::Tensor TestPred = torch::softmax(TestLogits);

    // =====================================================================
    // 8. Training Setup
    // =====================================================================
    const size_t EPOCHS = 25;
    std::vector<size_t> train_indices(60000);
    std::iota(train_indices.begin(), train_indices.end(), 0);

    std::random_device rd;
    std::mt19937 rng(rd());

    std::cout << "[Step 6] Beginning training execution...\n\n";
    std::cout << std::setw(6)  << "Epoch"
              << std::setw(20) << "Train Loss"
              << std::setw(18) << "Test Acc %"
              << std::setw(15) << "Time (ms)"
              << "\n";
    std::cout << "-----------------------------------------------------------------------\n";

    // =====================================================================
    // 9. Training Loop
    // =====================================================================
    for(size_t epoch = 1; epoch <= EPOCHS; epoch++) {
        auto epoch_start = std::chrono::high_resolution_clock::now();
        float epoch_loss = 0.0f;

        // -----------------------------------------------------------------
        // Shuffle Dataset
        // -----------------------------------------------------------------
        std::shuffle(train_indices.begin(), train_indices.end(), rng);

        // -----------------------------------------------------------------
        // Batch Loop
        // -----------------------------------------------------------------
        for(size_t batch = 0; batch < NUM_BATCHES; batch++) {
            size_t start = batch * BATCH_SIZE;

            // =============================================================
            // Batch Loading
            // =============================================================
            for(size_t b = 0; b < BATCH_SIZE; b++) {
                size_t row = train_indices[start + b];
                std::memcpy(&(*X_train->datapointer)[b * 784], &(*full_X_train->datapointer)[row * 784], 784 * sizeof(float));
                std::memcpy(&(*Y_train->datapointer)[b * 10], &(*full_Y_train->datapointer)[row * 10], 10 * sizeof(float));
            }

            // =============================================================
            // Gradient Reset
            // =============================================================
            for(auto& node : topo) {
                node->zero_grad();
            }

            // =============================================================
            // Forward Pass
            // =============================================================
            std::unordered_set<torch::Tensor> train_vis;
            Loss->forward(train_vis);

            // =============================================================
            // Root Gradient Initialization
            // =============================================================
            Loss->set_grad_to_unity();

            // =============================================================
            // Backward Pass
            // =============================================================
            for(auto it = topo.rbegin(); it != topo.rend(); ++it) {
                (*it)->backward();
            }

            // =============================================================
            // Parameter Updates
            // =============================================================
            W1->step(); W2->step(); W3->step(); W4->step(); W5->step();
            b1->step(); b2->step(); b3->step(); b4->step(); b5->step();

            epoch_loss += (*Loss->datapointer)[0];
        }

        auto epoch_end = std::chrono::high_resolution_clock::now();
        auto epoch_time = std::chrono::duration_cast<std::chrono::milliseconds>(epoch_end - epoch_start).count();

        // =================================================================
        // Evaluation
        // =================================================================
        std::unordered_set<torch::Tensor> test_vis;
        TestPred->forward(test_vis);

        size_t correct = 0;
        for(size_t i = 0; i < 10000; i++) {
            size_t pred_digit = 0;
            float best = (*TestPred->datapointer)[i * 10];
            for(size_t j = 1; j < 10; j++) {
                float val = (*TestPred->datapointer)[i * 10 + j];
                if(val > best) {
                    best = val;
                    pred_digit = j;
                }
            }
            if(static_cast<int>(pred_digit) == test_labels[i]) {
                correct++;
            }
        }

        float avg_loss = epoch_loss / static_cast<float>(NUM_BATCHES);
        float accuracy = 100.0f * static_cast<float>(correct) / 10000.0f;

        std::cout << std::setw(6)  << epoch
                  << std::setw(20) << std::fixed << std::setprecision(4) << avg_loss
                  << std::setw(18) << std::setprecision(2) << accuracy
                  << std::setw(13) << epoch_time << " ms\n";
    }

    // =====================================================================
    // 10. Final Diagnostics
    // =====================================================================
    std::cout << "-----------------------------------------------------------------------\n";
    std::cout << "Model training execution completed successfully!\n";
    std::cout << "\n==============================================================\n";
    std::cout << "ID\t\tTrue\tPred\tConfidence\n";
    std::cout << "==============================================================\n";

    std::unordered_set<torch::Tensor> final_vis;
    TestPred->forward(final_vis);

    for(size_t i = 0; i < 20; i++) {
        size_t pred_digit = 0;
        float best = (*TestPred->datapointer)[i * 10];
        for(size_t j = 1; j < 10; j++) {
            float val = (*TestPred->datapointer)[i * 10 + j];
            if(val > best) {
                best = val;
                pred_digit = j;
            }
        }
        std::cout << "[" << i << "]\t\t"
                  << test_labels[i] << "\t"
                  << pred_digit << "\t"
                  << std::fixed << std::setprecision(2) << best * 100.0f << "%\n";
    }

    std::cout << "==============================================================\n";
    auto execution_end = std::chrono::high_resolution_clock::now();
    std::cout << "\n[TIMING DIAGNOSTIC] Complete Runtime: "
              << std::chrono::duration_cast<std::chrono::milliseconds>(execution_end - execution_start).count()
              << " ms\n";
    std::cout << "=======================================================================\n";

    return 0;
}