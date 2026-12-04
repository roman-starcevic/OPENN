#pragma once

#include <stdint.h>
#include <stddef.h>

#include "../spec/spec.hpp"
#include "../matrix/matrix.hpp" // for MAX_ROW && MAX_COL

#include <stdexcept>

#define MEM_ALIGNMENT	64

struct	s_mem_region
{
    uint32_t		offset;
    uint16_t		rows;
    uint16_t		cols;
};

struct	s_layer_layout
{
	s_mem_region	W;
	s_mem_region	b;
};

struct	s_parameters_layout
{
	size_t			n_layer;
	size_t			byte_size;
	s_layer_layout	layers[MAX_LAYERS];
};

static inline size_t align_up(size_t offset)
{	return ((offset + (MEM_ALIGNMENT - 1)) & ~(MEM_ALIGNMENT - 1));	}

void				reserve_mem_region(size_t& cursor, s_mem_region& region, size_t rows, size_t cols);
s_parameters_layout	compute_parameters_layout(const s_model_spec& spec);
