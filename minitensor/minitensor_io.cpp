#include "minitensor_internal.hpp"

void				safe_read(int fd, uint8_t *data, size_t size)
{
	while (size)
	{
		const ssize_t n = read(fd, data, size);

		if (n < 0 && errno == EINTR)
			continue ;
		if (n <= 0)
			throw std::runtime_error("minitensor: read() failed");
		
		data += (size_t)n;
		size -= (size_t)n;
	}
}

s_minitensor_hdr	read_header(int fd)
{
	s_minitensor_hdr	hdr;

	safe_read(fd, (uint8_t*)&hdr, sizeof(hdr));
	validate_header(hdr);

	return (hdr);
}

void				safe_write(int fd, const uint8_t *data, size_t size)
{
	while (size != 0)
	{
		const size_t chunk = (size < (1u << 20) ? size : (1u << 20));
		const ssize_t n = write(fd, data, chunk);

		if (n < 0 && errno == EINTR)
			continue ;
		if (n <= 0)
			throw std::runtime_error("minitensor: safe_write() failed");

		data += (size_t)n;
		size -= (size_t)n;
	}
}

// a NULL payload creates, an empty param region
void 				write_file(const char *path, const s_model_spec& spec, const uint8_t *payload, size_t payload_size)
{
	if (!path || !path[0])
		throw std::invalid_argument("minitensor: invalid path");

	const size_t		file_size = checked_file_size(payload_size);
	s_minitensor_hdr	hdr = {};
	
	hdr.spec.input_size = spec.input_size;
	hdr.spec.output_size = spec.output_size;
	hdr.spec.n_hidden = spec.n_hidden;

	for (size_t i = 0; i < spec.n_hidden; ++i)
		hdr.spec.hidden[i] = spec.hidden[i];

	int fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
	if (fd < 0)
		throw std::runtime_error("minitensor: open() failed");

	try
	{
		// better than mmap here 
		// as posix_fallocate() will ensure the needed disk space is really available
		if (posix_fallocate(fd, 0, (off_t)file_size) != 0)
			throw std::runtime_error("minitensor: posix_fallocate() failed");

		safe_write(fd, (uint8_t*)&hdr, sizeof(hdr));
		if (payload)
			safe_write(fd, payload, payload_size);

		// apply ram change to disk mem
		if (fsync(fd) != 0)
			throw std::runtime_error("minitensor: fsync() failed");

		if (close(fd) != 0)
		{
			fd = -1;
			throw std::runtime_error("minitensor: close() failed");
		}
		fd = -1;
	}
	catch ( ... )
	{
		if (fd >= 0)
			close(fd);

		unlink(path);
		throw ;
	}
}
