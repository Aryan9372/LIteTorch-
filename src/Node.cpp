#include "../inc/Tensor.hpp"
#include "../inc/Node.hpp"
#include <vector>
#include <unordered_set>

namespace torch {
    void UnaryNode::topo_sort(std::unordered_set<Tensor>& vis, std::vector<Tensor>& topo_sort_array) {
        T1->topo_sort(vis, topo_sort_array);
    }

    void BinaryNode::topo_sort(std::unordered_set<Tensor>& vis, std::vector<Tensor>& topo_sort_array) {
        T1->topo_sort(vis, topo_sort_array);
        T2->topo_sort(vis, topo_sort_array);
    }
}