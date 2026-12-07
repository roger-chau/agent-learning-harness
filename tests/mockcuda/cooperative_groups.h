#pragma once
#include "cuda_runtime.h"
namespace cooperative_groups {
struct thread_block { void sync(); unsigned thread_rank(); };
thread_block this_thread_block();
struct cluster_group {
  void sync();
  unsigned block_rank();
  unsigned num_blocks();
  template <class T> T* map_shared_rank(T* addr, unsigned rank);
};
cluster_group this_cluster();
}
