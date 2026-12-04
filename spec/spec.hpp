#pragma once

#include <stdint.h>

#define MAX_HIDDEN_LAYERS 15
#define MAX_LAYERS        (MAX_HIDDEN_LAYERS + 1)

struct s_hidden_layer_spec
{
	uint16_t neurons;		// out dim
	uint16_t activation_id;	// activation func id
};

struct s_model_spec
{
	uint16_t			input_size;
	uint16_t			output_size;
	uint16_t			n_hidden;

	s_hidden_layer_spec	hidden[MAX_HIDDEN_LAYERS];
};

bool	valid_spec(const s_model_spec& spec);
bool	equal_spec(const s_model_spec& a, const s_model_spec& b);
