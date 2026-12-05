#pragma once

#include "../minitensor/minitensor.hpp"
#include "../workspace/workspace.hpp"
#include "../linear/linear.hpp"
#include "../activation/activation.hpp"
#include "../initialization/initialization.hpp"

#include <float.h> // FLT_MAX

class mlp
{
	private:
		minitensor&			params_;
		workspace&			ws_;
		linear				layers_[MAX_LAYERS];
		s_activation_ops	activations_[MAX_HIDDEN_LAYERS];
		
	public:
		mlp(minitensor& params, workspace& ws);

		matrix	forward(void);
		void	backward(void);
		void	sgd(float learning_rate);
		void	initialize(const e_init_func *init_list, size_t init_count, uint64_t rng_seed, uint64_t rng_stream);

	private:
		/* forbidden */
		mlp(const mlp& other);
		mlp& operator= (const mlp& other);
};
