// src/core/graph_dump.cpp - see include/lamina/core/graph_dump.hpp.
#include "lamina/core/graph_dump.hpp"

#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <vector>

namespace lamina::core {
namespace {

void put_hex(std::FILE* f, const void* p, size_t n) {
    const unsigned char* b = (const unsigned char*) p;
    for (size_t i = 0; i < n; ++i) std::fprintf(f, "%02x", b[i]);
}

}   // namespace

bool dump_graph(cudaGraph_t graph, const std::string& path, std::string& err) {
    size_t n = 0;
    if (cudaGraphGetNodes(graph, nullptr, &n) != cudaSuccess) {
        err = "graph dump: the graph's nodes could not be read";
        return false;
    }
    std::vector<cudaGraphNode_t> nodes(n);
    if (n > 0 && cudaGraphGetNodes(graph, nodes.data(), &n) != cudaSuccess) {
        err = "graph dump: the graph's nodes could not be read";
        return false;
    }
    std::unordered_map<cudaGraphNode_t, size_t> index;
    for (size_t i = 0; i < n; ++i) index[nodes[i]] = i;
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) {
        err = "graph dump: " + path + " could not be written";
        return false;
    }
    bool ok = true;
    for (size_t i = 0; i < n && ok; ++i) {
        cudaGraphNodeType type{};
        ok = cudaGraphNodeGetType(nodes[i], &type) == cudaSuccess;
        std::fprintf(f, "%zu", i);
        if (ok && type == cudaGraphNodeTypeKernel) {
            cudaKernelNodeParams p{};
            ok = cudaGraphKernelNodeGetParams(nodes[i], &p) == cudaSuccess;
            const char* name = nullptr;
            if (ok && cudaFuncGetName(&name, p.func) != cudaSuccess) name = nullptr;
            std::fprintf(f, " kernel %s grid %u,%u,%u block %u,%u,%u shared %u args", name != nullptr ? name : "?",
                         p.gridDim.x, p.gridDim.y, p.gridDim.z, p.blockDim.x, p.blockDim.y, p.blockDim.z,
                         p.sharedMemBytes);
            for (size_t a = 0; ok; ++a) {   // until the call past the last argument fails
                size_t off = 0, size = 0;
                if (cudaFuncGetParamInfo(p.func, a, &off, &size) != cudaSuccess) break;
                std::fputc(' ', f);
                put_hex(f, p.kernelParams[a], size);
            }
        } else if (ok && type == cudaGraphNodeTypeMemcpy) {
            cudaMemcpy3DParms p{};
            ok = cudaGraphMemcpyNodeGetParams(nodes[i], &p) == cudaSuccess;
            std::fprintf(f, " copy %p -> %p extent %zu,%zu,%zu kind %d", p.srcPtr.ptr, p.dstPtr.ptr, p.extent.width,
                         p.extent.height, p.extent.depth, (int) p.kind);
        } else if (ok && type == cudaGraphNodeTypeMemset) {
            cudaMemsetParams p{};
            ok = cudaGraphMemsetNodeGetParams(nodes[i], &p) == cudaSuccess;
            std::fprintf(f, " set %p value %u size %u width %zu height %zu pitch %zu", p.dst, p.value, p.elementSize,
                         p.width, p.height, p.pitch);
        } else if (ok && type == cudaGraphNodeTypeHost) {
            cudaHostNodeParams p{};
            ok = cudaGraphHostNodeGetParams(nodes[i], &p) == cudaSuccess;
            std::fprintf(f, " host %p user %p", (void*) p.fn, p.userData);
        } else if (ok) {
            std::fprintf(f, " type %d", (int) type);
        }
        size_t nd = 0;
        ok = ok && cudaGraphNodeGetDependencies(nodes[i], nullptr, nullptr, &nd) == cudaSuccess;
        std::vector<cudaGraphNode_t> deps(nd);
        ok = ok && (nd == 0 || cudaGraphNodeGetDependencies(nodes[i], deps.data(), nullptr, &nd) == cudaSuccess);
        std::fprintf(f, " after");
        for (cudaGraphNode_t d : deps) std::fprintf(f, " %zu", index[d]);
        std::fputc('\n', f);
    }
    (void) cudaGetLastError();   // (cudaFuncGetParamInfo's call past the last argument)
    if (std::fclose(f) != 0) ok = false;
    if (!ok) err = "graph dump: " + path + " is incomplete";
    return ok;
}

void dump_graph_if_asked(cudaGraph_t graph, const std::string& name) {
    const char* dir = std::getenv("LAMINA_GRAPH_DUMP");
    if (dir == nullptr || *dir == '\0') return;
    std::string err;
    if (!dump_graph(graph, std::string(dir) + "/" + name + ".txt", err))
        std::fprintf(stderr, "lamina: %s\n", err.c_str());
}

}   // namespace lamina::core
