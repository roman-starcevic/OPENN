#include "activation.hpp"

/*
	note fir futur opt:
		- __restrict__ keyword to express non-aliasing
		- ternary expression to help auto-vectorisation
		- custom implementation of std::exp() and std:tanh()
*/

/*
	understand that all the derivative functions implement a hadamard product
	as dZ contains: (the already coomputed value in mlp)
		dA[l] == dZ[l+1] * W[l+1]^T

	on entry:
		dZ contains dA[l]

	on exit:
		dZ contains dZ[l] = dA[l] hadamard f'(Z[l])	

	where:
		A[l] = f(Z[l])

	the local dervatives are computed from
	the activation output A[l],
	avoiding to preserve Z[l] in memory

	to improve performance, matrices are traversed directly from the raw addr,
	to improves cache-locality and facilitate copiler auto-vectorisation (SSE, AVX ...)
	
	therefore dZ and A must have :
		- identical shapes
		- no memory overlap
		- identical contiguous order (mem layout)

	identical shapes ad contiguous order will be checked in debug mode using: mat_compatible()

	the #DEBUG_MODE will not be compiled on release
*/

#ifdef DEBUG_MODE
	static bool	mat_compatible(const matrix& a, const matrix& b)
	{
		if (a.empty() || b.empty())
			return (false);
		
		if (a.get_col() != b.get_col() || a.get_row() != b.get_row())
			return (false);

		return ((a.contiguous_rows() && b.contiguous_rows()) || (a.contiguous_cols() && b.contiguous_cols()));
	}
#endif

/*
	Rectified Linear Unit

	will set to 0 any value inferior to zero
*/
void	activation::relu(matrix& Z)
{
	#ifdef DEBUG_MODE
		if (Z.empty())
			throw std::invalid_argument("relu: bad shape");
	#endif

	float	*data = Z.get_data();
	size_t	n = Z.size_floats();

	for (size_t i = 0; i < n; i++)
	{
		// data[i] = (data[i] < 0.0f) ? 0.0f : data[i];
		float& x = data[i];

		if (x < 0.0f)
			x = 0.0f;
	}
}

void	activation::relu_derivative_hadamard(matrix& dZ, const matrix& A)
{
	#ifdef DEBUG_MODE
		if (!mat_compatible(dZ, A))
			throw std::invalid_argument("relu_derivative_hadamard: incompatible matrices");
	#endif

	float		*data_dZ = dZ.get_data();
	const float	*data_A = A.get_data(); 
	size_t		n = dZ.size_floats();

	for (size_t i = 0; i < n; i++)
	{
		// data_dZ[i] = (data_A[i] <= 0.0f) ? 0.0f : data_dZ[i];
		if (data_A[i] <= 0.0f)
			data_dZ[i] = 0.0f;
	}
}

/*
	Leaky Rectified Linear Unit

	will multiply all the value inferior than 0.0f
	by ALPHA (default to 0.1f)
*/
void	activation::leaky_relu(matrix& Z)
{
	#ifdef DEBUG_MODE
		if (Z.empty())
			throw std::invalid_argument("leaky_relu: bad shape");
	#endif

	float	*data = Z.get_data();
	size_t	n = Z.size_floats();

	for (size_t i = 0; i < n; i++)
	{
		float& x = data[i];

		if (x < 0.0f)
			x *= LEAKY_RELU_ALPHA;
	}
}

void	activation::leaky_relu_derivative_hadamard(matrix& dZ, const matrix& A)
{
	#ifdef DEBUG_MODE
		if (!mat_compatible(dZ, A))
			throw std::invalid_argument("leaky_relu_derivative_hadamard: incompatible matrices");
	#endif

	float		*data_dZ = dZ.get_data();
	const float	*data_A = A.get_data(); 
	size_t		n = dZ.size_floats();

	for (size_t i = 0; i < n; i++)
	{
		if (data_A[i] <= 0.0f)
			data_dZ[i] *= LEAKY_RELU_ALPHA;
	}
}

/*
	Hyperbolic Tangent activation

	note for later:
		lets also implement this function from scratch when we can
*/
void	activation::tanh(matrix& Z)
{
	#ifdef DEBUG_MODE
		if (Z.empty())
			throw std::invalid_argument("tanh: bad shape");
	#endif

	float	*data = Z.get_data();
	size_t	n = Z.size_floats();

	for (size_t i = 0; i < n; i++)
		data[i] = std::tanh(data[i]);
}

void	activation::tanh_derivative_hadamard(matrix& dZ, const matrix& A)
{
	#ifdef DEBUG_MODE
		if (!mat_compatible(dZ, A))
			throw std::invalid_argument("tanh_derivative_hadamard: incompatible matrices");
	#endif

	float		*data_dZ = dZ.get_data();
	const float	*data_A = A.get_data(); 
	size_t		n = dZ.size_floats();

	for (size_t i = 0; i < n; i++)
	{
		const float a = data_A[i];
		data_dZ[i] *= 1.0f - a * a;
	}
}

/*
	numerically stable Sigmoid

	for x >= 0:
		sigmoid(x) = 1 / (1 + exp(-x))

	for x < 0:
		sigmoid(x) = exp(x) / (1 + exp(x))

	both branches keep the exp argument non-positive to prevent exp overflow
*/
void	activation::sigmoid(matrix& Z)
{
	#ifdef DEBUG_MODE
		if (Z.empty())
			throw std::invalid_argument("sigmoid: bad shape");
	#endif

	float	*data = Z.get_data();
	size_t	n = Z.size_floats();

	for (size_t i = 0; i < n; i++)
	{
		float&	x = data[i];

		if (x >= 0.0f)
			x = 1.0f / (1.0f + std::exp(-x));
		else
		{
			const float e = std::exp(x);
			x = e / (1.0f + e);
		}
	}
}

void	activation::sigmoid_derivative_hadamard(matrix& dZ, const matrix& A)
{
	#ifdef DEBUG_MODE
		if (!mat_compatible(dZ, A))
			throw std::invalid_argument("sigmoid_derivative_hadamard: incompatible matrices");
	#endif

	float		*data_dZ = dZ.get_data();
	const float	*data_A = A.get_data(); 
	size_t		n = dZ.size_floats();

	for (size_t i = 0; i < n; i++)
	{
		const float x = data_A[i];
		data_dZ[i] *= x * (1.0f - x);
	}
}

/*
	Solver for parsed config
*/
s_activation_ops	activation::resolve_activation(e_activation type)
{
	static const s_activation_ops lut_act[MAX_ACT] = {
		{relu,			relu_derivative_hadamard},
		{leaky_relu,	leaky_relu_derivative_hadamard},
		{sigmoid,		sigmoid_derivative_hadamard},
		{tanh,			tanh_derivative_hadamard}};

	if (type < 0 || type >= MAX_ACT)
			throw std::invalid_argument("mlp: unsupported activation");
		
	return (lut_act[type]);
}
