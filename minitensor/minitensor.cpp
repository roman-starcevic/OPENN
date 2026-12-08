#include "minitensor.hpp"
#include "minitensor_internal.hpp"

void create_minitensor(const char *path, const s_model_spec& spec)
{
	validate_platform();

	const s_parameters_layout	layout = compute_parameters_layout(spec);

	write_file(path, spec, NULL, layout.byte_size);
}

void minitensor::save(const char *destination_path) const
{
	write_file(destination_path, spec_, data_ui8(), layout_.byte_size);
}

minitensor::minitensor(const char *path)
:	addr_(NULL), file_size_(0), spec_(), layout_()
{
	if (!path || !path[0])
		throw std::invalid_argument("minitensor: invalid path");
	
	validate_platform();

	int fd = open(path, O_RDONLY | O_CLOEXEC);
	if (fd < 0)
		throw std::runtime_error("minitensor open() failed");

	void	*mapping = MAP_FAILED;
	size_t	size;

	try
	{
		struct stat st;

		if (fstat(fd, &st) != 0)
			throw std::runtime_error("minitensor: fstat() failed");

		if (!S_ISREG(st.st_mode) || st.st_size < (off_t)MT_HEADER_SIZE)
			throw std::runtime_error("minitensor: invalid file");

		s_minitensor_hdr			hdr = read_header(fd);
		const s_parameters_layout	layout = compute_parameters_layout(hdr.spec);
		size = checked_file_size(layout.byte_size);

		if ((uintmax_t)st.st_size != (uintmax_t)size)
			throw std::runtime_error("minitensor: invalid file size");

		mapping = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
		if (mapping == MAP_FAILED)
			throw std::bad_alloc();

		if (close(fd) != 0)
		{
			fd = -1;
			throw std::runtime_error("minitensor: close() failed");
		}

		fd = -1;

		spec_ = hdr.spec;
		layout_ = layout;
		file_size_ = size;
		addr_ = (uint8_t *)mapping;
	}
	catch ( ... )
	{
		if (mapping != MAP_FAILED)
			munmap(mapping, size);

		if (fd >= 0)
			close(fd);

		throw ;
	}
}

// same layout as the other constructor without creating a file on disk
// will be usefull to estimate the hardware cost, without running an experiment
minitensor::minitensor(const s_model_spec& spec)
: addr_(NULL), file_size_(0), spec_(), layout_()
{
	validate_platform();
	layout_ = compute_parameters_layout(spec);
	file_size_ = checked_file_size(layout_.byte_size);

	s_minitensor_hdr hdr = {};
	hdr.spec.input_size = spec.input_size;
	hdr.spec.output_size = spec.output_size;
	hdr.spec.n_hidden = spec.n_hidden;
	
	for (size_t i = 0; i < spec.n_hidden; ++i)
		hdr.spec.hidden[i] = spec.hidden[i];
	
	validate_header(hdr);

	void	*mapping = mmap(NULL, file_size_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (mapping == MAP_FAILED)
		throw std::bad_alloc();

	addr_ = static_cast<uint8_t*>(mapping);
	spec_ = hdr.spec;

	std::memcpy(addr_, &hdr, sizeof(hdr));
	// anonymous mappings are zero filled by OS, no need to init the rest
}


minitensor::~minitensor(void)
{	munmap(addr_, file_size_);	}
