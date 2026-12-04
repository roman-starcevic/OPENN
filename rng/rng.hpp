#pragma once

#include <stdint.h>
#include <stdexcept>

/*
	Basic Random Number Generator 

	using pcg32 : XSH-RR
	Xor-Shift High - Random Rotate

	src:
	https://www.pcg-random.org/download.html
	https://en.wikipedia.org/wiki/Permuted_congruential_generator
*/

/*
	future implementation:

	bring integer span for shuffle dataset for epochs gen
*/

class rng
{
	private:
		uint64_t	state_;
		uint64_t	inc_;

	public:
		rng(uint64_t seed, uint64_t stream)
		:	state_(0),
			inc_((stream << 1u) | 1u) // ensure odd number
		{
			gen_u32();
			state_ += seed;
			gen_u32();
		}

		uint32_t	gen_u32(void)
		{
			const uint64_t	old_state = state_;

			// no need to bitshift odd bit on (inc_ | 1u)
			// as constructor already ensure this requirement
			state_ = old_state * 6364136223846793005ULL + inc_;

			// XSH
			const uint32_t	xorshifted = ((old_state >> 18u) ^ old_state) >> 27u;
			
			// RR
			const uint32_t	rot = old_state >> 59u;

			return ((xorshifted >> rot) | (xorshifted << ((-rot) & 31)));
		}

		double		uniform_real(double lower_bound, double upper_bound)
		{
			#ifdef DEBUG_MODE
				if (lower_bound >= upper_bound)
					throw std::logic_error("rng::uniform_real: invalid lower and higher bounds values");
			#endif

			// u = r / r_span, in range 0 to 1
			double u = (double)gen_u32() / ((double)UINT32_MAX + 1.0); // + 1 because UINT32_MAX is not equal to 2^32 exactly

			// x = lower + u * (upper - lower)
			return (lower_bound + u * (upper_bound - lower_bound));
		}
};
