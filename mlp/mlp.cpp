#include "mlp.hpp"

mlp::mlp(minitensor& params, workspace& ws)
:	params_(params),
	ws_(ws)
{
	const size_t	n = params_.n_layers();
	
	if (!n || n > MAX_LAYERS)
		throw std::invalid_argument("mlp: invalid layer count");
	
	if (!ws_.compatible(params_.spec()))
		throw std::invalid_argument("mlp: incompatible workspace");

	uint8_t			*addr = params_.data_ui8();

	for (size_t i = 0; i < n; i++)
	{
		// init layers params
		const s_mem_region& reg_W = params_.layout().layers[i].W;
		const s_mem_region&	reg_b = params_.layout().layers[i].b;

		matrix				W((float*)(addr + reg_W.offset), reg_W.rows, reg_W.cols);
		matrix				b((float*)(addr + reg_b.offset), reg_b.rows, reg_b.cols);

		layers_[i] = linear(W, b);

		// init layer activation func()
		if (i + 1 < n)
		{
			const e_activation act = (e_activation)params_.spec().hidden[i].activation_id;
			activations_[i] = activation::resolve_activation(act);
		}
	}
}

matrix	mlp::forward(void)
{
	const size_t n = params_.n_layers();

	for (size_t i = 0; i < n; i++)
	{
		const matrix	input = ws_.A(i);
		matrix			output = ws_.A(i + 1);

		// Z is non activated neuron
		// Z = X * W^T + b
		layers_[i].forward(input, output);

		// A = f(Z)
		// only for hidden layers
		// last layer return raw logit with no activation
		if (i + 1 < n)
			activations_[i].forward(output);
	}

	return (ws_.A(n));
}

void	mlp::backward(void)
{
	if (!ws_.training())
		throw std::logic_error("mlp::backward: training workspace required");

	const size_t n = params_.n_layers();
	
	// full traverse from last linear to first
	for (size_t i = n; i-- > 0;)
	{
		const matrix	input = ws_.A(i);

		// gradients entering current layer
		matrix			dZ = ws_.dZ(i);

		// applied changes to parameters
		matrix			dW = ws_.dW(i);
		matrix			db = ws_.db(i);

		// hidden layers only
		// dZ = dA hadamar f'(Z)
		// at the first pass this code is not executed as dZ is already initialized by the LOSS func (eg. p-y / ?)
		if (i + 1 < n)
		{
			// this is including mat adhamar dZ by dA
			// get  A layer+1
			matrix activated = ws_.A(i + 1);
			// dZ = dA * relu'(Z)
			activations_[i].backward(dZ, activated);
		}

		// here dZ is where we init the next dZ
		if (i > 0)
		{
			// compute gradients for previous hidden layers
			matrix dA_prev = ws_.dZ(i - 1);
			layers_[i].backward(input, dZ, dW, db, &dA_prev);
		}
		else
		{
			// no need to propagate to pixels input layer
			layers_[i].backward(input, dZ, dW, db, NULL);
		}
	}
}

static inline void	sgd_update(matrix& parameter, const matrix& gradient, float learning_rate)
{
	for (size_t r = 0; r < parameter.get_row(); r++)
		for (size_t c = 0; c < parameter.get_col(); c++)
			parameter.at(r, c) -= learning_rate * gradient.at(r, c);
}

void	mlp::sgd(float learning_rate)
{
	if (!ws_.training())
		throw std::logic_error("mlp::sgd: training workspace required");

	if (!(learning_rate >= 0.0f && learning_rate <= FLT_MAX))
		throw std::invalid_argument("mlp::sgd: invalid learning rate");

	const size_t n = params_.n_layers();

	for (size_t i = 0; i < n; i++)
	{
		sgd_update(layers_[i].weight(), ws_.dW(i), learning_rate);
		sgd_update(layers_[i].bias(), ws_.db(i), learning_rate);
	}
}

/*
auto weight init

	ReLU / Leaky ReLU	: he-kaiming
	Sigmoid / Tanh		: xavier-glorot
	output layer		: xavier (keras dense default)

	explicit user choices always take priority against auto mode
*/
static void	init_weight_auto(matrix& m, rng& random, s_activation_ops *act)
{
	// !act signify last layer, will be auto attributed to xavier (like keras)
	if (!act || act->forward == activation::sigmoid || act->forward == activation::tanh)
		init_xavier(m, random);
	else if (act->forward == activation::relu || act->forward == activation::leaky_relu)
		init_he(m, random);
	else
		throw std::logic_error("init_weight_auto(): error unknown activation func()");
}

static void init_weight(matrix& m, e_init_func func_type, rng& random, s_activation_ops *act)
{
	if (func_type == INIT_HE)
		init_he(m, random);
	else if (func_type == INIT_XAVIER)
		init_xavier(m, random);
	else if (func_type == INIT_LECUN)
		init_lecun(m, random);
	else if (func_type == INIT_ZERO)
		init_zero(m);
	else if (func_type == INIT_AUTO)
		init_weight_auto(m, random, act);	
	else
		throw std::logic_error("init_weight(): error unknown activation func_type");
}

void	mlp::initialize(const e_init_func *init_list, size_t init_count, uint64_t rng_seed, uint64_t rng_stream)
{
	rng					random(rng_seed, rng_stream);
	size_t				n = ws_.n_layers();
	s_activation_ops	*act;

	if (!init_list || init_count != n)
		throw std::invalid_argument("mlp::initialize: invalid init list []");

	for (size_t i = 0; i < n; i++)
	{
		if (i + 1 == n)
			act = NULL;
		else
			act = &activations_[i];

		init_weight(layers_[i].weight(), init_list[i], random, act);
		init_zero(layers_[i].bias());
	}
}
