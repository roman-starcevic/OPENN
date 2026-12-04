#pragma once

#include "../matrix/matrix.hpp"

class linear
{
	private:
		matrix	weights_;
		matrix	bias_;

	public:
		linear(void)
		:	weights_(), bias_()
		{	}

		linear(matrix weights, matrix bias)
		:	weights_(weights), bias_(bias)
		{
			#ifdef DEBUG_MODE
				if (weights.empty() || bias.empty() || 
					bias.get_row() != 1 || 
					bias.get_col() != weights.get_row())
					throw std::invalid_argument("linear: invalid shapes");
			#endif
		}

		// Z = X Wt + b
		void	forward(const matrix& X, matrix& Z) const
		{
			mat_mul(X, weights_.transpose(), Z);
			mat_add_row_vec(Z, bias_);
		}

		void	backward(const matrix& A, const matrix& dZ, matrix& dW, matrix& db, matrix *previous_layer_dZ)	const
		{
			// Param gradients
			mat_mul(dZ.transpose(), A, dW);
			mat_col_sum(dZ, db);

			// back-propagation to input (layer - 1)
			// this value will be used as the next dZ=
			// dZ[l-1] = hadamar(dZ[l] * W[l], dA[l - 1])
			if (previous_layer_dZ)
				mat_mul(dZ, weights_, *previous_layer_dZ);
			// for now we only compute dZ[l] * W[l]
			// the hadamar product will be applied externally during the derivative activation function 
			// the if checks if we are at the first layer, if its the case: no need to propagate the gradient
		}

		// getters
		matrix&			weight(void)			{	return (weights_);	}
		matrix&			bias(void)				{	return (bias_);		}
		const matrix&	weight(void)	const	{	return (weights_);	}
		const matrix&	bias(void)		const	{	return (bias_);		}
};
