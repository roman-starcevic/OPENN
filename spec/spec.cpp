#include "spec.hpp"

#include "../activation/activation.hpp"
#include "../matrix/matrix.hpp"

bool valid_spec(const s_model_spec& spec)
{
	if (!spec.input_size || spec.input_size > MAX_SIDE_SIZE)
		return (false);

	if (spec.output_size < 2 || spec.output_size > UINT8_MAX)
		return (false);

	if (spec.n_hidden > MAX_HIDDEN_LAYERS)
		return (false);
	
	for (size_t i = 0; i < spec.n_hidden; i++)
	{
		const s_hidden_layer_spec& layer = spec.hidden[i];

		if (!layer.neurons || layer.neurons > MAX_SIDE_SIZE)
			return (false);

		if (layer.activation_id >= MAX_ACT)
			return (false);
	}

	return (true);
}

bool equal_spec(const s_model_spec& a, const s_model_spec& b)
{
	if (!valid_spec(a) || !valid_spec(b))
		return (false);

	if (a.input_size != b.input_size || a.output_size != b.output_size || a.n_hidden != b.n_hidden)
		return (false);

	for (size_t i = 0; i < a.n_hidden; i++)
	{
		if (a.hidden[i].neurons != b.hidden[i].neurons || a.hidden[i].activation_id != b.hidden[i].activation_id)
			return (false);
	}

	return (true);
}