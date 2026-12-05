#include "../minitensor/minitensor.hpp"
#include "../activation/activation.hpp"

#include <cassert>
#include <cstring>
#include <cstdlib>
#include <string>
#include <stdexcept>

#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

#ifdef NDEBUG
# error "Tests require assertions to be enabled"
#endif

// layers: 3 ; 5 ; 2
static const s_model_spec	spec =
{
	3, // input size
	2, // output size
	1, // hidden layers count
	{
		{5, ACT_RELU} // hidden.1
	}
};

static void	check_zero(const minitensor& mt)
{
	for (size_t i = 0; i < mt.layout().byte_size; ++i)
		assert(mt.data_ui8()[i] == 0);
}

static void	check_alignment(const minitensor& mt)
{
	const s_parameters_layout&	layout = mt.layout();
	const uint8_t				*base = mt.data_ui8();

	for (size_t i = 0; i < layout.n_layer; ++i)
	{
		const s_layer_layout&	layer = layout.layers[i];

		assert((uintptr_t)(base + layer.W.offset) % 64 == 0);
		assert((uintptr_t)(base + layer.b.offset) % 64 == 0);
	}
}

static void	test_create(const char *path)
{
	create_minitensor(path, spec);

	struct stat	st;

	assert(stat(path, &st) == 0);
	assert(st.st_size == 328);

	minitensor	mt(path, MT_INFER);

	assert(mt.file_size() == 328);
	assert(mt.layout().byte_size == 200);
	assert(mt.layout().n_layer == 2);

	assert(equal_spec(mt.spec(), spec));

	check_zero(mt);
	check_alignment(mt);
}

static void	test_read_only(const char *path)
{
	minitensor	mt(path, MT_INFER);

	try
	{
		mt.writable_data();
		assert(false);
	}
	catch (const std::logic_error&)
	{	}
}

static void	test_save(const char *original, const char *destination)
{
	minitensor					mt(original, MT_TRAIN);
	uint8_t						*base = mt.writable_data();
	const s_parameters_layout&	layout = mt.layout();

	float	*W0 = (float*)(base + layout.layers[0].W.offset);
	float	*b0 = (float*)(base + layout.layers[0].b.offset);
	float	*W1 = (float*)(base + layout.layers[1].W.offset);
	float	*b1 = (float*)(base + layout.layers[1].b.offset);

	W0[0] = 42.0f;
	W0[14] = -2.0f;
	b0[4] = 3.0f;
	W1[9] = 1.5f;
	b1[1] = -0.5f;

	// og file must remain unchanged
	{
		minitensor src(original, MT_INFER);

		check_zero(src);
	}

	mt.save(destination);

	// saved file must contain the new params
	{
		minitensor	saved(destination, MT_INFER);

		assert(equal_spec(saved.spec(), spec));
		assert(saved.file_size() == mt.file_size());
		assert(0 == std::memcmp(saved.data_ui8(), mt.data_ui8(), layout.byte_size));

		check_alignment(saved);
	}
}

static void	test_exclusive_creation(const char *path)
{
	// path already contains trained params
	try
	{
		create_minitensor(path, spec);
		assert(false);
	}
	catch (const std::runtime_error&)
	{	}

	minitensor	mt(path, MT_INFER);

	const float	*W = (const float*)mt.data_ui8();

	// existing file must no change
	assert(W[0] == 42.0f);
	assert(W[14] == -2.0f);

	try
	{
		mt.save(path);
		assert(false);
	}
	catch (const std::runtime_error&)
	{	}

	minitensor	reopened(path, MT_INFER);

	assert(0 == std::memcmp(mt.data_ui8(), reopened.data_ui8(), mt.layout().byte_size));
}

static void	test_invalid_spec(const char *path)
{
	const s_model_spec	invalid = {};

	try
	{
		create_minitensor(path, invalid);
		assert(false);
	}
	catch (const std::invalid_argument&)
	{	}

	assert(access(path, F_OK) == -1);
}

static void	overwrite_byte(const char *path, off_t offset, uint8_t value)
{
	int	fd = open(path, O_WRONLY);

	assert(fd >= 0);
	assert(pwrite(fd, &value, 1, offset) == 1);
	assert(close(fd) == 0);
}

static void	test_invalid_header(const char *path)
{
	// corrupt fields independently
	const off_t	offsets[] = {
		4, // invalid hidden layer count
		10, // unused hidden layer
		66, // first reserved byte
		127}; // last reserved byte

	for (size_t i = 0; i < sizeof(offsets) / sizeof(offsets[0]); ++i)
	{
		overwrite_byte(path, offsets[i], 0xFF);

		try
		{
			minitensor	mt(path, MT_INFER);
			assert(false);
		}
		catch (const std::invalid_argument&)
		{	}

		// restore og header
		overwrite_byte(path, offsets[i], i == 0 ? 1 : 0);
	}

	// restored file must be valid
	minitensor	mt(path, MT_INFER);

	assert(equal_spec(mt.spec(), spec));
}

static void	test_invalid_file_size(const char *path)
{
	const off_t	sizes[] = {
		127,	// truncated hdr
		327,	// truncated params
		329};	// unexpected trailing byte

	for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i)
	{
		assert(truncate(path, sizes[i]) == 0);

		try
		{
			minitensor	mt(path, MT_INFER);
			assert(false);
		}
		catch (const std::runtime_error&)
		{	}

		// recreate a valid file for the next iteration
		assert(unlink(path) == 0);

		create_minitensor(path, spec);
	}
}

int	main(void)
{
	char	directory[] = "/tmp/openn-mt-XXXXXX";

	assert(mkdtemp(directory) != NULL);

	const std::string	original = std::string(directory) + "/original.mt";
	const std::string	saved = std::string(directory) + "/saved.mt";
	const std::string	invalid = std::string(directory) + "/invalid.mt";

	test_create(original.c_str());
	test_read_only(original.c_str());

	test_save(original.c_str(),saved.c_str());

	test_exclusive_creation(saved.c_str());
	test_invalid_spec(invalid.c_str());

	test_invalid_header(original.c_str());
	test_invalid_file_size(original.c_str());

	// clean
	assert(unlink(original.c_str()) == 0);
	assert(unlink(saved.c_str()) == 0);
	assert(rmdir(directory) == 0);

	return (0);
}
