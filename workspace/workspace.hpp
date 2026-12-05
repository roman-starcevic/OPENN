#pragma once

#include <sys/mman.h>
#include <stdexcept>
#include <new>

#include "../spec/spec.hpp"
#include "../memory/memory.hpp" // for s_mem region
#include "../matrix/matrix.hpp"

struct s_workspace_layout
{
	size_t			total_bytes;	// alloc size
	size_t			max_batch;
	size_t			n_layers;
	size_t			label_offset;	// memory byte offset
	bool			training;		// will determine the allocation of the training matrices

	// forward
	s_mem_region	A[MAX_LAYERS + 1];

	//  backward
	s_mem_region	dZ[MAX_LAYERS]; // intermediate gradient
	s_mem_region	dW[MAX_LAYERS];
	s_mem_region	db[MAX_LAYERS];
};

s_workspace_layout compute_ws_layout(const s_model_spec& spec, size_t max_batch, bool training);

class workspace
{
	private:
		s_model_spec		spec_;
		s_workspace_layout	layout_;
		size_t				batch_;
		uint8_t				*addr_;

		matrix	view(const s_mem_region& region, size_t rows);

	public:
		workspace(const s_model_spec& spec, size_t max_batch, bool training);
		~workspace(void);

		void	set_batch(size_t batch);
		size_t	batch(void)								const;
		size_t	max_batch(void)							const;

		matrix	A(size_t idx);
		matrix	dZ(size_t idx);
		matrix	dW(size_t idx);
		matrix	db(size_t idx);

		uint8_t	*labels(void);

		bool	training(void)							const;
		bool	compatible(const s_model_spec& spec)	const;
		size_t	total_bytes(void)						const;
		size_t	n_layers(void)							const;
		const s_workspace_layout& layout(void)			const;
		
	private:
		/* forbidden */
		workspace(const workspace& other);
		workspace& operator= (const workspace& other);
	
};
