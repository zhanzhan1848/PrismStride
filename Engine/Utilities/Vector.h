#pragma once
#include "CommonHeaders.h"
#include <cstdlib>
#include <type_traits>

namespace prism::utl
{
	// A vector class similar to std::vector with basic functionality
	// The user can specify in the template argument whether they want
	// elements' destructor to be called when being removed or while
	// clearing/destructing the vector.
	template <typename T, bool destruct = true>
	class vector
	{
	public:
		// Default constructor. Doesn't allocate memory
		vector() = default;

		// Constructor resizes the vector and initializes 'count' items.
		constexpr explicit vector(u64 count)
		{
			resize(count);
		}

		// Constructor resize the vector and initializes 'count' items using 'value'
		constexpr explicit vector(u64 count, const T& value)
		{
			resize(count, value);
		}

		template<typename it,
			typename = typename std::enable_if_t<
				!std::is_same_v<typename std::iterator_traits<it>::value_type, void>>>
		constexpr explicit vector(it first, it last)
		{
			for (; first != last; ++first)
			{
				emplace_back(*first);
			}
		}

		// Copy-constructor, Constructs by copying another vector. The items
		// in the copied vector must be copyable
		constexpr vector(const vector& o)
		{
			*this = o;
		}

		// Move-constructor. Constructs by moving another vector.
		// The original vector will be empty after move.
		constexpr vector(vector&& o)
			: _capacity{ o._capacity }, _size{ o._size }, _data{ o._data }
		{
			o.reset();
		}

		// Copy-assignment operator. Clears this vector and copies items
		// from another vector. The items must be copyable
		constexpr vector& operator=(const vector& o)
		{
			assert(this != std::addressof(o));
			if (this != std::addressof(o))
			{
				clear();
				reserve(o._size);
				for (auto& item : o)
				{
					emplace_back(item);
				}
				assert(_size == o._size);
			}
			return *this;
		}

		// Move-assignment operator. Frees all resources in this vector and
		// moves the other vector into this one.
		constexpr vector& operator=(vector&& o)
		{
			assert(this != std::addressof(o));
			if (this != std::addressof(o))
			{
				destroy();
				move(o);
			}
			return *this;
		}

		// Destructs the vector and its items as specified in template argument
		~vector() { destroy(); }

		// Inserts an item at the end of the vector by copying 'value'
		constexpr void push_back(const T& value)
		{
			emplace_back(value);
		}

		// Inserts an item at the end of the vector by moving 'value'
		constexpr void push_back(T&& value)
		{
			emplace_back(std::move(value));
		}

		// Copy- or move-consrtucts an item at the end of the vector
		template<typename... params>
		constexpr decltype(auto) emplace_back(params&&... p)
		{
			if (_size == _capacity)
			{
				reserve(((_capacity + 1) * 3) >> 1); //reserve 50% more
			}
			assert(_size < _capacity);

			T *const item{ new (std::addressof(_data[_size])) T(std::forward<params>(p)...) };
			++_size;
			return *item;
		}

		// Resizes the vector and initializes new items with their default value
		constexpr void resize(u64 new_size)
		{
			static_assert(std::is_default_constructible<T>::value,
				"Type must be default-constructible.");
			if (new_size > _size)
			{
				reserve(new_size);
				while (_size < new_size)
				{
					emplace_back();
				}
			}
			else if (new_size < _size)
			{
				if constexpr (destruct)
				{
					destruct_range(new_size, _size);
				}
				_size = new_size;
			}

			// Do nothing if new_size == _size
			assert(new_size == _size);
		}

		// Resizes the vector and initializes new items by copying 'value'
		constexpr void resize(u64 new_size, const T& value)
		{
			static_assert(std::is_copy_constructible<T>::value,
				"Type must be copy-constructible.");
			if (new_size > _size)
			{
				reserve(new_size);
				while (_size < new_size)
				{
					emplace_back(value);
				}
			}
			else if (new_size < _size)
			{
				if constexpr (destruct)
				{
					destruct_range(new_size, _size);
				}
				_size = new_size;
			}

			// Do nothing if new_size == _size
			assert(new_size == _size);
		}

		// Allocates memory to contain the specified number of items.
		constexpr void reserve(u64 new_capacity)
		{
			if (new_capacity > _capacity)
			{
				if constexpr (std::is_trivially_copyable_v<T> || !std::is_move_constructible_v<T>)
				{
					// Trivially copyable: realloc's bitwise copy is safe and efficient.
					// Non-move-constructible (e.g. Metal RHI types with deleted copy/move):
					// these are "trivially relocatable" in practice, so realloc works.
					void* new_buffer{ realloc(_data, new_capacity * sizeof(T)) };
					assert(new_buffer);
					if (new_buffer)
					{
						_data = static_cast<T*>(new_buffer);
						_capacity = new_capacity;
					}
				}
				else
				{
					// Move-constructible but not trivially copyable (std::unique_ptr,
					// std::string, etc.): realloc's bitwise copy is UB because it frees
					// old memory without running destructors, leaving dangling pointers.
					T* new_buffer{ static_cast<T*>(malloc(new_capacity * sizeof(T))) };
					assert(new_buffer);
					if (new_buffer)
					{
						for (u64 i = 0; i < _size; ++i)
						{
							if constexpr (!destruct && sizeof(T) > sizeof(u32))
							{
								// utl::free_list tombstones removed slots with 0xCC in
								// [sizeof(u32), sizeof(T)). Never invoke T(T&&) on a dead
								// slot — moving poisoned bytes corrupts std::string/ComPtr
								// and clears the tombstone, causing Shutdown() to crash.
								const u8* raw = reinterpret_cast<const u8*>(std::addressof(_data[i]));
								bool dead = true;
								for (u64 b = sizeof(u32); b < sizeof(T); ++b)
								{
									if (raw[b] != 0xcc) { dead = false; break; }
								}
								if (dead)
								{
									memcpy(static_cast<void*>(std::addressof(new_buffer[i])),
									       static_cast<const void*>(std::addressof(_data[i])), sizeof(T));
									continue;
								}
							}
							new (std::addressof(new_buffer[i])) T(std::move(_data[i]));
							_data[i].~T();
						}
						if (_data) free(_data);
						_data = new_buffer;
						_capacity = new_capacity;
					}
				}
			}
		}

		// Removes the item at specified index.
		constexpr T *const erase(u64 index)
		{
			assert(_data && index < _size);
			return erase(std::addressof(_data[index]));
		}

		// Removes the item at specified location
		constexpr T *const erase(T *const item)
		{
			assert(_data && item >= std::addressof(_data[0]) &&
				item < std::addressof(_data[_size]));
			if constexpr (destruct) item->~T();
			--_size;
			if (item < std::addressof(_data[_size]))
			{
				memcpy(item, item + 1, (std::addressof(_data[_size]) - item) * sizeof(T));
			}
			return item;
		}

		// Same as erase() but faster beacuse it just copies the last item.
		constexpr T *const erase_unordered(u64 index)
		{
			assert(_data && index < _size);
			return erase_unordered(std::addressof(_data[index]));
		}

		// Same as erase() but faster beacuse it just copies the last item.
		constexpr T *const erase_unordered(T *const item)
		{
			assert(_data && item >= std::addressof(_data[0]) &&
				item < std::addressof(_data[_size]));
			if constexpr (destruct) item->~T();
			--_size;
			if (item < std::addressof(_data[_size]))
			{
				memcpy(item, std::addressof(_data[_size]), sizeof(T));
			}
			return item;
		}

		// Inserts an element at the specified position.
		// Returns pointer to the inserted element.
		constexpr T* insert(T* const pos, const T& value)
		{
			return insert(pos, 1, value);
		}

		// Inserts an element at the specified position by moving.
		// Returns pointer to the inserted element.
		constexpr T* insert(T* const pos, T&& value)
		{
			assert(pos >= std::addressof(_data[0]) && pos <= std::addressof(_data[_size]));
			const u64 index = pos - std::addressof(_data[0]);
			if (_size == _capacity)
			{
				reserve(((_capacity + 1) * 3) >> 1);
			}
			assert(_size < _capacity);

			// Move elements to make space
			T* const insertPos = std::addressof(_data[index]);
			if (index < _size)
			{
				memmove(insertPos + 1, insertPos, (_size - index) * sizeof(T));
			}

			new (insertPos) T(std::move(value));
			++_size;
			return insertPos;
		}

		// Inserts multiple copies of an element at the specified position.
		// Returns pointer to the first inserted element.
		constexpr T* insert(T* const pos, u64 count, const T& value)
		{
			assert(pos >= std::addressof(_data[0]) && pos <= std::addressof(_data[_size]));
			if (count == 0) return pos;

			const u64 index = pos - std::addressof(_data[0]);
			if (_size + count > _capacity)
			{
				reserve(((_size + count) * 3) >> 1);
			}
			assert(_size + count <= _capacity);

			// Move elements to make space
			T* const insertPos = std::addressof(_data[index]);
			if (index < _size)
			{
				memmove(insertPos + count, insertPos, (_size - index) * sizeof(T));
			}

			// Insert copies of value
			for (u64 i = 0; i < count; ++i)
			{
				new (insertPos + i) T(value);
			}
			_size += count;
			return insertPos;
		}

		// Inserts elements from range [first, last) at the specified position.
		// Returns pointer to the first inserted element.
		template<typename InputIt>
		constexpr T* insert(T* const pos, InputIt first, InputIt last)
		{
			assert(pos >= std::addressof(_data[0]) && pos <= std::addressof(_data[_size]));
			const u64 count = last - first;
			if (count == 0) return pos;

			const u64 index = pos - std::addressof(_data[0]);
			if (_size + count > _capacity)
			{
				reserve(((_size + count) * 3) >> 1);
			}
			assert(_size + count <= _capacity);

			// Move elements to make space
			T* const insertPos = std::addressof(_data[index]);
			if (index < _size)
			{
				memmove(insertPos + count, insertPos, (_size - index) * sizeof(T));
			}

			// Insert elements from range
			u64 i = 0;
			for (InputIt it = first; it != last; ++it, ++i)
			{
				new (insertPos + i) T(*it);
			}
			_size += count;
			return insertPos;
		}

		// Assigns new contents to the vector, replacing its current contents.
		// Assigns count copies of value.
		constexpr void assign(u64 count, const T& value)
		{
			clear();
			reserve(count);
			for (u64 i = 0; i < count; ++i)
			{
				emplace_back(value);
			}
		}

		// Assigns new contents to the vector, replacing its current contents.
		// Assigns elements from range [first, last).
		template<typename InputIt>
		constexpr void assign(InputIt first, InputIt last)
		{
			clear();
			for (; first != last; ++first)
			{
				emplace_back(*first);
			}
		}
		// Clears the vector and destruct items as specified in template argument.
		constexpr void clear()
		{
			if constexpr (destruct)
			{
				destruct_range(0, _size);
			}
			_size = 0;
		}

		// Swap teo vectors
		constexpr void swap(vector& o)
		{
			if (this != std::addressof(o))
			{
				auto temp(std::move(o));
				o.move(*this);
				move(temp);
			}
		}

		// Pointer to the start of data. Might be null.
		[[nodiscard]] constexpr T* data()
		{
			return _data;
		}

		// Pointer to the start of data. Might be null.
		[[nodiscard]] constexpr T *const data() const
		{
			return _data;
		}

		// Return true if vector is empty
		[[nodiscard]] constexpr bool empty() const
		{
			return _size == 0;
		}

		// Return the number of items in the vector
		[[nodiscard]] constexpr u64 size() const
		{
			return _size;
		}

		// Return the current capacity of the vector
		[[nodiscard]] constexpr u64 capacity() const
		{
			return _capacity;
		}

		// Indexing operator. Returns a reference to the item at specified index.
		[[nodiscard]] constexpr T& operator[](u64 index)
		{
			assert(_data && index < _size);
			return _data[index];
		}

		// Indexing operator. Returns a constant reference to the item at specified index.
		[[nodiscard]] constexpr const T& operator[](u64 index) const
		{
			assert(_data && index < _size);
			return _data[index];
		}

		// Return a reference to the first item. Will fault the application if called
		// when the vector is empty
		[[nodiscard]] constexpr T& font()
		{
			assert(_data && _size);
			return _data[0];
		}

		// Return a constant reference to the first item. Will fault the application if called
		// when the vector is empty
		[[nodiscard]] constexpr const T& font() const
		{
			assert(_data && _size);
			return _data[0];
		}

		// Return a reference to the last item. Will fault the application if called
		// when the vector is empty
		[[nodiscard]] constexpr T& back()
		{
			assert(_data && _size);
			return _data[_size - 1];
		}

		// Return a constant reference to the last item. Will fault the application if called
		// when the vector is empty
		[[nodiscard]] constexpr const T& back() const
		{
			assert(_data && _size);
			return _data[_size - 1];
		}

		// Return a pointer to the first item. Returns null when vector is empty
		[[nodiscard]] constexpr T* begin()
		{
			return std::addressof(_data[0]);
		}

		// Return a constant pointer to the first item. Returns null when vector is empty
		[[nodiscard]] constexpr const T* begin() const
		{
			return std::addressof(_data[0]);
		}

		// Return a pointer to the last item. Returns null when vector is empty
		[[nodiscard]] constexpr T* end()
		{
			assert(!(_data == nullptr && _size > 0));
			return std::addressof(_data[_size]);
		}

		// Return a constant pointer to the last item. Returns null when vector is empty
		[[nodiscard]] constexpr const T* end() const
		{
			assert(!(_data == nullptr && _size > 0));
			return std::addressof(_data[_size]);
		}

	private:
		constexpr void move(vector& o)
		{
			_capacity = o._capacity;
			_size = o._size;
			_data = o._data;
			o.reset();
		}

		constexpr void reset()
		{
			_capacity = 0;
			_size = 0;
			_data = nullptr;
		}

		constexpr void destruct_range(u64 first, u64 last)
		{
			assert(destruct);
			assert(first <= _size && last <= _size && first <= last);
			if (_data)
			{
				for (; first != last; ++first)
				{
					_data[first].~T();
				}
			}
		}

		constexpr void destroy()
		{
			assert([&] { return _capacity ? _data != nullptr : _data == nullptr; }());
			clear();
			_capacity = 0;
			if (_data) free(_data);
			_data = nullptr;
		}

		u64													_capacity{ 0 };
		u64													_size{ 0 };
		T*													_data{ nullptr };
	};
}
