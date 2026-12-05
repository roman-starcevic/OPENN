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

minitensor::minitensor(const char *path, e_minitensor_mode mode)
:	addr_(NULL), file_size_(0), spec_(), layout_(), mode_(mode)
{
	if (!path || !path[0] || (mode != MT_INFER && mode != MT_TRAIN))
		throw std::invalid_argument("minitensor: invalid path or mode");
	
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

		int prot = PROT_READ;
		if (mode == MT_TRAIN)
			prot |= PROT_WRITE;

		mapping = mmap(NULL, size, prot, MAP_PRIVATE, fd, 0);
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

minitensor::~minitensor(void)
{	munmap(addr_, file_size_);	}
