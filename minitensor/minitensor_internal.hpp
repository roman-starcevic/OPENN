#pragma once

#include "minitensor.hpp"
#include "../activation/activation.hpp"

#include <limits.h>
#include <sys/types.h>
#include <limits>
#include <stdexcept>

struct s_minitensor_hdr
{
	s_model_spec	spec;
	uint8_t			reserved[62];
};

void				safe_read(int fd, uint8_t *data, size_t size);
s_minitensor_hdr	read_header(int fd);
void				safe_write(int fd, const uint8_t *data, size_t size);
void				write_file(const char *path, const s_model_spec& spec, const uint8_t *payload, size_t payload_size);

inline void		validate_header(const s_minitensor_hdr& hdr)
{
	if (hdr.spec.n_hidden > MAX_HIDDEN_LAYERS || !valid_spec(hdr.spec))
		throw std::invalid_argument("minitensor: invalid model spec");

	/* implementation specific */

	for (size_t i = hdr.spec.n_hidden; i < MAX_HIDDEN_LAYERS; ++i)
	{
		if (hdr.spec.hidden[i].neurons || hdr.spec.hidden[i].activation_id)
			throw std::invalid_argument("minitensor: nonzero unused layer");
	}

	for (size_t i = 0; i < sizeof(hdr.reserved); ++i)
	{
		if (hdr.reserved[i])
			throw std::invalid_argument("minitensor: nonzero reserved byte");
	}
}

inline void		validate_platform(void)
{
	const uint16_t		ui16 = 1;
	const float			fp = 1.0f;
	const unsigned char	*ui16_addr = (const unsigned char*)&ui16;
	const unsigned char	*fp_addr = (const unsigned char*)&fp;

	if (CHAR_BIT != 8 || ui16_addr[0] != 1 || ui16_addr[1] != 0 || sizeof(float) != 4 ||
		!std::numeric_limits<float>::is_iec559 ||
		fp_addr[0] != 0 || fp_addr[1] != 0 || fp_addr[2] != 0x80 || fp_addr[3] != 0x3F)
		throw std::runtime_error("minitensor: unsupported platform");
}

inline size_t	checked_file_size(size_t payload_size)
{
	if (payload_size > SIZE_MAX - MT_HEADER_SIZE)
		throw std::overflow_error("minitensor: file size overflow");

	const size_t	size = MT_HEADER_SIZE + payload_size;

	if ((uintmax_t)size > (uintmax_t)std::numeric_limits<off_t>::max())
		throw std::overflow_error("minitensor: file size overflow");

	return (size);
}

/*
	binary fmt invariants
	compilation will fail if the layout change

	equivalent c++11 static_assert()
*/
typedef char check_hidden_spec_layout
[(
	sizeof(s_hidden_layer_spec) == 4
	&& offsetof(s_hidden_layer_spec, neurons) == 0
	&& offsetof(s_hidden_layer_spec, activation_id) == 2
) ? 1 : -1];

typedef char check_model_spec_layout
[(
	MAX_HIDDEN_LAYERS == 15
	&& sizeof(s_model_spec) == 66
	&& offsetof(s_model_spec, input_size) == 0
	&& offsetof(s_model_spec, output_size) == 2
	&& offsetof(s_model_spec, n_hidden) == 4
	&& offsetof(s_model_spec, hidden) == 6
) ? 1 : -1];

typedef char check_minitensor_layout
[(
	sizeof(s_minitensor_hdr) == 128
	&& MT_HEADER_SIZE == 128
	&& offsetof(s_minitensor_hdr, spec) == 0
	&& offsetof(s_minitensor_hdr, reserved) == 66
	&& MEM_ALIGNMENT == 64
) ? 1 : -1];
