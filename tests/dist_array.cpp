/*
 *  This file is a part of TiledArray.
 *  Copyright (C) 2013  Virginia Tech
 *
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program.  If not, see <http://www.gnu.org/licenses/>.
 *
 */

#include <unistd.h>
#include <chrono>
#include <cstdio>
#include <random>

#include <madness/world/binary_fstream_archive.h>
#include <madness/world/text_fstream_archive.h>

#include <array_fixture.h>
#include "../src/TiledArray/dist_array.h"
#include "TiledArray/pmap/hash_pmap.h"
#include "TiledArray/pmap/replicated_pmap.h"
#include "TiledArray/pmap/round_robin_pmap.h"
#include "archive_file_utils.h"
#include "sparse_threshold_guard.h"
#include "tiledarray.h"
#include "unit_test_config.h"

using namespace TiledArray;

ArrayFixture::ArrayFixture()
    : shape_tensor(tr.tiles_range(), 0.0),
      world(*GlobalFixture::world),
      a(world, tr) {
  for (ArrayN::range_type::const_iterator it = a.tiles_range().begin();
       it != a.tiles_range().end(); ++it)
    if (a.is_local(*it))
      a.set(*it, world.rank() + 1);  // Fill the tile at *it (the index)

  for (std::size_t i = 0; i < tr.tiles_range().volume(); ++i) {
    if (i % 3) shape_tensor[i] = 1.0;
  }

  b = decltype(b)(world, tr, TiledArray::SparseShape<float>(shape_tensor, tr));
  for (SpArrayN::range_type::const_iterator it = b.tiles_range().begin();
       it != b.tiles_range().end(); ++it)
    if (!b.is_zero(*it) && b.is_local(*it))
      b.set(*it, world.rank() + 1);  // Fill the tile at *it (the index)

  world.gop.fence();
}

ArrayFixture::~ArrayFixture() { GlobalFixture::world->gop.fence(); }

using TiledArray::test::make_unique_filename_template;
using TiledArray::test::ScopedArchiveFiles;
using TiledArray::test::to_parallel_archive_file_name;

BOOST_FIXTURE_TEST_SUITE(array_suite, ArrayFixture)

BOOST_AUTO_TEST_CASE(constructors) {
  // Construct a dense array
  BOOST_REQUIRE_NO_THROW(ArrayN ad(world, tr));
  ArrayN ad(world, tr);

  // Check that none of the tiles have been set.
  for (ArrayN::const_iterator it = ad.begin(); it != ad.end(); ++it)
    BOOST_CHECK(!it->probe());

  // Construct a dense array in default world
  {
    BOOST_REQUIRE_NO_THROW(ArrayN ad(tr));
    ArrayN ad(tr);
    BOOST_CHECK_EQUAL(ad.world().id(), get_default_world().id());
  }

  // Construct a sparse array
  BOOST_REQUIRE_NO_THROW(
      SpArrayN as(world, tr, TiledArray::SparseShape<float>(shape_tensor, tr)));
  SpArrayN as(world, tr, TiledArray::SparseShape<float>(shape_tensor, tr));

  // Check that none of the tiles have been set.
  for (SpArrayN::const_iterator it = as.begin(); it != as.end(); ++it)
    BOOST_CHECK(!it->probe());

  // now fill it
  BOOST_REQUIRE_NO_THROW(as.fill(1));

  // Construct a sparse array in default world
  {
    BOOST_REQUIRE_NO_THROW(
        SpArrayN as(tr, TiledArray::SparseShape<float>(shape_tensor, tr)));
    SpArrayN as(tr, TiledArray::SparseShape<float>(shape_tensor, tr));
    BOOST_CHECK_EQUAL(as.world().id(), get_default_world().id());
  }

  // Construct a sparse array from another sparse array
  {
    auto op = [](auto& result, const auto& input) { result = input.clone(); };
    BOOST_REQUIRE_NO_THROW(SpArrayN as1(as, op));
  }
}

BOOST_AUTO_TEST_CASE(single_tile_initializer_list_ctors) {
  // Create a vector with an initializer list
  {
    detail::vector_il<double> il{1, 2, 3};
    TArray<double> a_vector(world, il);
    for (typename TArray<double>::value_type tile : a_vector) {
      auto itr = tile.begin();
      for (auto i : il) {
        BOOST_CHECK_EQUAL(i, *itr);
        ++itr;
      }
    }

    // now with default world
    {
      TArray<double> a_vector(il);
      BOOST_CHECK_EQUAL(a_vector.world().id(), get_default_world().id());
    }
  }

  // Create a matrix with an initializer list
  {
    detail::matrix_il<double> il{{1, 2, 3}, {4, 5, 6}};
    TArray<double> a_matrix(world, il);
    for (typename TArray<double>::value_type tile : a_matrix) {
      auto itr = tile.begin();
      for (auto i : il) {
        for (auto j : i) {
          BOOST_CHECK_EQUAL(j, *itr);
          ++itr;
        }
      }
    }

    // now with default world
    {
      TArray<double> a_matrix(il);
      BOOST_CHECK_EQUAL(a_matrix.world().id(), get_default_world().id());
    }
  }

  // Create a rank 3 tensor with an initializer list
  {
    detail::tensor3_il<double> il{{{
                                       1,
                                       2,
                                   },
                                   {3, 4}},
                                  {{5, 6}, {7, 8}}};
    TArray<double> a_tensor3(world, il);
    for (typename TArray<double>::value_type tile : a_tensor3) {
      auto itr = tile.begin();
      for (auto i : il) {
        for (auto j : i) {
          for (auto k : j) {
            BOOST_CHECK_EQUAL(k, *itr);
            ++itr;
          }
        }
      }
    }

    // now with default world
    {
      TArray<double> a_tensor3(il);
      BOOST_CHECK_EQUAL(a_tensor3.world().id(), get_default_world().id());
    }
  }

  // Create a rank 4 tensor with an initializer list
  {
    detail::tensor4_il<double> il{{{{
                                        1,
                                        2,
                                    },
                                    {3, 4}},
                                   {{5, 6}, {7, 8}}}};
    TArray<double> a_tensor4(world, il);
    for (typename TArray<double>::value_type tile : a_tensor4) {
      auto itr = tile.begin();
      for (auto i : il) {
        for (auto j : i) {
          for (auto k : j) {
            for (auto l : k) {
              BOOST_CHECK_EQUAL(l, *itr);
              ++itr;
            }
          }
        }
      }
    }

    // now with default world
    {
      TArray<double> a_tensor4(il);
      BOOST_CHECK_EQUAL(a_tensor4.world().id(), get_default_world().id());
    }
  }

  // Create a rank 5 tensor with an initializer list
  {
    detail::tensor5_il<double> il{{{{{
                                         1,
                                         2,
                                     },
                                     {3, 4}},
                                    {{5, 6}, {7, 8}}}}};
    TArray<double> a_tensor5(world, il);
    for (typename TArray<double>::value_type tile : a_tensor5) {
      auto itr = tile.begin();
      for (auto i : il) {
        for (auto j : i) {
          for (auto k : j) {
            for (auto l : k) {
              for (auto m : l) {
                BOOST_CHECK_EQUAL(m, *itr);
                ++itr;
              }
            }
          }
        }
      }
    }

    // now with default world
    {
      TArray<double> a_tensor5(il);
      BOOST_CHECK_EQUAL(a_tensor5.world().id(), get_default_world().id());
    }
  }

  // Create a rank 6 tensor with an initializer list
  {
    detail::tensor6_il<double> il{{{{{{
                                          1,
                                          2,
                                      },
                                      {3, 4}},
                                     {{5, 6}, {7, 8}}}}}};
    TArray<double> a_tensor6(world, il);
    for (typename TArray<double>::value_type tile : a_tensor6) {
      auto itr = tile.begin();
      for (auto i : il) {
        for (auto j : i) {
          for (auto k : j) {
            for (auto l : k) {
              for (auto m : l) {
                for (auto n : m) {
                  BOOST_CHECK_EQUAL(n, *itr);
                  ++itr;
                }
              }
            }
          }
        }
      }
    }

    // now with default world
    {
      TArray<double> a_tensor6(il);
      BOOST_CHECK_EQUAL(a_tensor6.world().id(), get_default_world().id());
    }
  }
}

BOOST_AUTO_TEST_CASE(multi_tile_initializer_list_ctors) {
  // Create a vector with an initializer list
  {
    detail::vector_il<double> il{1, 2, 3};
    TiledRange tr{{0, 1, 3}};
    TArray<double> a_vector(world, tr, il);
    BOOST_CHECK_EQUAL(a_vector.size(), 2);

    // now with default world
    {
      TArray<double> a_vector(tr, il);
      BOOST_CHECK_EQUAL(a_vector.world().id(), get_default_world().id());
    }
  }

  {
    detail::matrix_il<double> il{{1, 2, 3}, {4, 5, 6}};
    TiledRange tr{{0, 1, 2}, {0, 1, 3}};
    TArray<double> a_matrix(world, tr, il);
    BOOST_CHECK_EQUAL(a_matrix.size(), 4);

    // now with default world
    {
      TArray<double> a_matrix(tr, il);
      BOOST_CHECK_EQUAL(a_matrix.world().id(), get_default_world().id());
    }
  }

  {
    detail::tensor3_il<double> il{{{1, 2, 3}, {4, 5, 6}},
                                  {{7, 8, 9}, {10, 11, 12}}};
    TiledRange tr{{0, 1, 2}, {0, 1, 2}, {0, 1, 3}};
    TArray<double> a_tensor(world, tr, il);
    BOOST_CHECK_EQUAL(a_tensor.size(), 8);

    // now with default world
    {
      TArray<double> a_tensor(tr, il);
      BOOST_CHECK_EQUAL(a_tensor.world().id(), get_default_world().id());
    }
  }

  {
    detail::tensor4_il<double> il{
        {{{1, 2, 3}, {4, 5, 6}}, {{7, 8, 9}, {10, 11, 12}}},

        {{{13, 14, 15}, {16, 17, 18}}, {{19, 20, 21}, {22, 23, 24}}}};
    TiledRange tr{{0, 1, 2}, {0, 1, 2}, {0, 1, 2}, {0, 1, 3}};
    TArray<double> a_tensor(world, tr, il);
    BOOST_CHECK_EQUAL(a_tensor.size(), 16);

    // now with default world
    {
      TArray<double> a_tensor(tr, il);
      BOOST_CHECK_EQUAL(a_tensor.world().id(), get_default_world().id());
    }
  }

  {
    detail::tensor5_il<double> il{
        {{{{1, 2, 3}, {4, 5, 6}}, {{7, 8, 9}, {10, 11, 12}}},
         {{{13, 14, 15}, {16, 17, 18}}, {{19, 20, 21}, {22, 23, 24}}}},

        {{{{1, 2, 3}, {4, 5, 6}}, {{7, 8, 9}, {10, 11, 12}}},
         {{{13, 14, 15}, {16, 17, 18}}, {{19, 20, 21}, {22, 23, 24}}}}};
    TiledRange tr{{0, 1, 2}, {0, 1, 2}, {0, 1, 2}, {0, 1, 2}, {0, 1, 3}};
    TArray<double> a_tensor(world, tr, il);
    BOOST_CHECK_EQUAL(a_tensor.size(), 32);

    // now with default world
    {
      TArray<double> a_tensor(tr, il);
      BOOST_CHECK_EQUAL(a_tensor.world().id(), get_default_world().id());
    }
  }

  {
    detail::tensor6_il<double> il{
        {{{{{1, 2, 3}, {4, 5, 6}}, {{7, 8, 9}, {10, 11, 12}}},
          {{{13, 14, 15}, {16, 17, 18}}, {{19, 20, 21}, {22, 23, 24}}}},
         {{{{1, 2, 3}, {4, 5, 6}}, {{7, 8, 9}, {10, 11, 12}}},
          {{{13, 14, 15}, {16, 17, 18}}, {{19, 20, 21}, {22, 23, 24}}}}},

        {{{{{1, 2, 3}, {4, 5, 6}}, {{7, 8, 9}, {10, 11, 12}}},
          {{{13, 14, 15}, {16, 17, 18}}, {{19, 20, 21}, {22, 23, 24}}}},
         {{{{1, 2, 3}, {4, 5, 6}}, {{7, 8, 9}, {10, 11, 12}}},
          {{{13, 14, 15}, {16, 17, 18}}, {{19, 20, 21}, {22, 23, 24}}}}}};
    TiledRange tr{{0, 1, 2}, {0, 1, 2}, {0, 1, 2},
                  {0, 1, 2}, {0, 1, 2}, {0, 1, 3}};
    TArray<double> a_tensor(world, tr, il);
    BOOST_CHECK_EQUAL(a_tensor.size(), 64);

    // now with default world
    {
      TArray<double> a_tensor(tr, il);
      BOOST_CHECK_EQUAL(a_tensor.world().id(), get_default_world().id());
    }
  }
}

BOOST_AUTO_TEST_CASE(all_owned) {
  std::size_t count = 0ul;
  for (std::size_t i = 0ul; i < tr.tiles_range().volume(); ++i)
    if (a.owner(i) == GlobalFixture::world->rank()) ++count;
  world.gop.sum(count);

  // Check that all tiles are in the array
  BOOST_CHECK_EQUAL(tr.tiles_range().volume(), count);
}

BOOST_AUTO_TEST_CASE(owner) {
  // Test to make sure everyone agrees who owns which tiles.
  std::shared_ptr<ProcessID> group_owner(new ProcessID[world.size()],
                                         std::default_delete<ProcessID[]>());

  ordinal_type o = 0;
  for (ArrayN::range_type::const_iterator it = a.tiles_range().begin();
       it != a.tiles_range().end(); ++it, ++o) {
    // Check that local ownership agrees
    const int owner = a.owner(*it);
    BOOST_CHECK_EQUAL(a.owner(o), owner);

    // Get the owner from all other processes
    int count = (owner == world.rank() ? 1 : 0);
    world.gop.sum(count);
    // Check that only one node claims ownership
    BOOST_CHECK_EQUAL(count, 1);

    std::fill_n(group_owner.get(), world.size(), 0);
    group_owner.get()[world.rank()] = owner;
    world.gop.reduce(group_owner.get(), world.size(), std::plus<ProcessID>());

    // Check that everyone agrees who the owner of the tile is.
    BOOST_CHECK(
        (std::find_if(group_owner.get(), group_owner.get() + world.size(),
                      std::bind(std::not_equal_to<ProcessID>(), owner,
                                std::placeholders::_1)) ==
         (group_owner.get() + world.size())));
  }
}

BOOST_AUTO_TEST_CASE(is_local) {
  // Test to make sure everyone agrees who owns which tiles.

  ordinal_type o = 0;
  for (ArrayN::range_type::const_iterator it = a.tiles_range().begin();
       it != a.tiles_range().end(); ++it, ++o) {
    // Check that local ownership agrees
    const bool local_tile = a.owner(o) == world.rank();
    BOOST_CHECK_EQUAL(a.is_local(*it), local_tile);
    BOOST_CHECK_EQUAL(a.is_local(o), local_tile);

    // Find out how many claim ownership
    int count = (local_tile ? 1 : 0);
    world.gop.sum(count);

    // Check how many process claim ownership
    // "There can be only one!"
    BOOST_CHECK_EQUAL(count, 1);
  }
}

BOOST_AUTO_TEST_CASE(find_local) {
  for (ArrayN::range_type::const_iterator it = a.tiles_range().begin();
       it != a.tiles_range().end(); ++it) {
    if (a.is_local(*it)) {
      Future<ArrayN::value_type> tile = a.find(*it);

      BOOST_CHECK(tile.probe());

      const int value = world.rank() + 1;
      for (ArrayN::value_type::iterator it = tile.get().begin();
           it != tile.get().end(); ++it)
        BOOST_CHECK_EQUAL(*it, value);
    }
  }

  for (auto&& tile_idx : a.tiles_range()) {
    if (a.is_local(tile_idx)) {
      const Future<ArrayN::value_type>& const_tile_fut = a.find_local(tile_idx);
      Future<ArrayN::value_type>& nonconst_tile_fut = a.find_local(tile_idx);

      const int value = world.rank() + 1;
      BOOST_CHECK(const_tile_fut.probe());
      const auto& const_tile_ref = const_tile_fut.get();
      for (auto&& val : const_tile_ref) {
        BOOST_CHECK_EQUAL(val, value);
      }

      BOOST_CHECK(nonconst_tile_fut.probe());
      const auto& nonconst_tile_ref = nonconst_tile_fut.get();
      for (auto&& val : nonconst_tile_ref) {
        BOOST_CHECK_EQUAL(val, value);
      }

    } else {
      // Check that an exception is thrown when using a default constructed
      // object
      BOOST_CHECK_TA_ASSERT(a.find_local(tile_idx), TiledArray::Exception);
    }
  }
}

BOOST_AUTO_TEST_CASE(find_remote) {
  for (ArrayN::range_type::const_iterator it = a.tiles_range().begin();
       it != a.tiles_range().end(); ++it) {
    if (!a.is_local(*it)) {
      Future<ArrayN::value_type> tile = a.find(*it);

      const int owner = a.owner(*it);
      for (ArrayN::value_type::iterator it = tile.get().begin();
           it != tile.get().end(); ++it)
        BOOST_CHECK_EQUAL(*it, owner + 1);
    }
  }
}

BOOST_AUTO_TEST_CASE(fill_tiles) {
  ArrayN a(world, tr);

  for (ArrayN::range_type::const_iterator it = a.tiles_range().begin();
       it != a.tiles_range().end(); ++it) {
    if (a.is_local(*it)) {
      a.set(*it, 0);  // Fill the tile at *it (the index) with 0

      Future<ArrayN::value_type> tile = a.find(*it);

      // Check that the range for the constructed tile is correct.
      BOOST_CHECK_EQUAL(tile.get().range(), tr.make_tile_range(*it));

      for (ArrayN::value_type::iterator it = tile.get().begin();
           it != tile.get().end(); ++it)
        BOOST_CHECK_EQUAL(*it, 0);
    }
  }
}

BOOST_AUTO_TEST_CASE(assign_tiles) {
  std::vector<int> data;
  ArrayN a(world, tr);

  for (ArrayN::range_type::const_iterator it = a.tiles_range().begin();
       it != a.tiles_range().end(); ++it) {
    ArrayN::trange_type::range_type range = a.trange().make_tile_range(*it);
    if (a.is_local(*it)) {
      if (data.size() < range.volume()) data.resize(range.volume(), 1);
      a.set(*it, data.begin());

      Future<ArrayN::value_type> tile = a.find(*it);
      BOOST_CHECK(tile.probe());

      // Check that the range for the constructed tile is correct.
      BOOST_CHECK_EQUAL(tile.get().range(), tr.make_tile_range(*it));

      for (ArrayN::value_type::iterator it = tile.get().begin();
           it != tile.get().end(); ++it)
        BOOST_CHECK_EQUAL(*it, 1);
    }
  }
}

BOOST_AUTO_TEST_CASE(clone) {
  std::vector<int> data;
  ArrayN a(world, tr);

  // Init tiles with random data
  a.init_tiles([](const Range& range) -> TensorI {
    std::default_random_engine generator(
        std::chrono::system_clock::now().time_since_epoch().count());
    std::uniform_int_distribution<int> distribution(0, 100);

    TensorI tile(range);
    tile.inplace_unary([&](int& value) { value = distribution(generator); });
    return tile;
  });

  ArrayN ca;
  BOOST_REQUIRE_NO_THROW(ca = TiledArray::clone(a));

  // Check array data are equal
  BOOST_CHECK(!(ca.id() == a.id()));
  BOOST_CHECK_EQUAL(ca.world().id(), a.world().id());
  BOOST_CHECK_EQUAL(ca.trange(), a.trange());
  BOOST_CHECK_EQUAL_COLLECTIONS(ca.pmap()->begin(), ca.pmap()->end(),
                                a.pmap()->begin(), a.pmap()->end());

  // Check that array tiles are equal
  for (typename ArrayN::ordinal_type index = 0ul; index < a.size(); ++index) {
    // Check that per-tile information is the same
    BOOST_CHECK_EQUAL(ca.owner(index), a.owner(index));
    BOOST_CHECK_EQUAL(ca.is_local(index), a.is_local(index));
    BOOST_CHECK_EQUAL(ca.is_zero(index), a.is_zero(index));

    // Skip non-local tiles
    if (!a.is_local(index)) continue;

    const TensorI t = a.find(index).get();
    const TensorI ct = ca.find(index).get();

    // Check that tile data is the same but held in different memory locations
    BOOST_CHECK_NE(ct.data(), t.data());
    BOOST_CHECK_EQUAL(ct.range(), t.range());
    BOOST_CHECK_EQUAL_COLLECTIONS(ct.begin(), ct.end(), t.begin(), t.end());
  }
}

BOOST_AUTO_TEST_CASE(truncate) {
  auto b_trunc0 = b.clone();
  BOOST_CHECK_NO_THROW(b_trunc0.truncate());
  auto b_trunc1 = b.clone();
  BOOST_CHECK_NO_THROW(
      b_trunc1.truncate(std::numeric_limits<
                        typename decltype(b)::shape_type::value_type>::max()));
  BOOST_CHECK(std::distance(b_trunc1.begin(), b_trunc1.end()) == 0);
}

BOOST_AUTO_TEST_CASE(make_replicated) {
  // Get a copy of the original process map
  std::shared_ptr<const ArrayN::pmap_interface> distributed_pmap = a.pmap();

  // Convert array to a replicated array.
  BOOST_REQUIRE_NO_THROW(a.make_replicated());

  // check for cda7b8a33b85f9ebe92bc369d6a362c94f1eae40 bug
  for (const auto& tile : a) {
    BOOST_CHECK(tile.get().size() != 0);
  }

  if (GlobalFixture::world->size() == 1)
    BOOST_CHECK(!a.pmap()->is_replicated());
  else
    BOOST_CHECK(a.pmap()->is_replicated());

  // Check that all the data is local
  for (std::size_t i = 0; i < a.size(); ++i) {
    BOOST_CHECK(a.is_local(i));
    BOOST_CHECK_EQUAL(a.pmap()->owner(i), GlobalFixture::world->rank());
    Future<ArrayN::value_type> tile = a.find(i);
    BOOST_CHECK_EQUAL(tile.get().range(), a.trange().make_tile_range(i));
    for (ArrayN::value_type::const_iterator it = tile.get().begin();
         it != tile.get().end(); ++it)
      BOOST_CHECK_EQUAL(*it, distributed_pmap->owner(i) + 1);
  }
}

BOOST_AUTO_TEST_CASE(serialization_by_tile) {
  decltype(a) acopy(a.world(), a.trange(), a.shape());

  const auto nproc = world.size();
  if (nproc > 1) {  // use BufferOutputArchive if more than 1 node ...
    const std::size_t buf_size = 1000000;  // "big enough" buffer
    auto buf = std::make_unique<unsigned char[]>(buf_size);
    madness::archive::BufferOutputArchive oar(buf.get(), buf_size);

    for (auto tile : a) {
      BOOST_REQUIRE_NO_THROW(oar & tile.get());
    }

    std::size_t nbyte = oar.size();
    BOOST_REQUIRE(nbyte < buf_size);
    oar.close();

    madness::archive::BufferInputArchive iar(buf.get(), nbyte);
    for (auto tile : acopy) {
      decltype(acopy)::value_type tile_value;
      BOOST_REQUIRE_NO_THROW(iar & tile_value);
      tile.future().set(std::move(tile_value));
    }
    iar.close();

    buf.reset();
  } else {  // ... else use TextFstreamOutputArchive
    char archive_file_name[] = "tmp.XXXXXX";
    make_unique_filename_template(archive_file_name);
    madness::archive::TextFstreamOutputArchive oar(archive_file_name);

    for (auto tile : a) {
      BOOST_REQUIRE_NO_THROW(oar & tile.get());
    }

    oar.close();

    madness::archive::TextFstreamInputArchive iar(archive_file_name);
    for (auto tile : acopy) {
      decltype(acopy)::value_type tile_value;
      BOOST_REQUIRE_NO_THROW(iar & tile_value);
      tile.future().set(std::move(tile_value));
    }
    iar.close();

    std::remove(archive_file_name);
  }

  BOOST_CHECK_EQUAL(a.trange(), acopy.trange());
  BOOST_REQUIRE(a.shape() == acopy.shape());
  BOOST_CHECK_EQUAL_COLLECTIONS(a.begin(), a.end(), acopy.begin(), acopy.end());
}

BOOST_AUTO_TEST_CASE(dense_serialization) {
  char archive_file_name[] = "tmp.XXXXXX";
  make_unique_filename_template(archive_file_name);
  madness::archive::BinaryFstreamOutputArchive oar(archive_file_name);
  a.serialize(oar);

  oar.close();

  madness::archive::BinaryFstreamInputArchive iar(archive_file_name);
  decltype(a) aread;
  aread.serialize(iar);

  BOOST_CHECK_EQUAL(aread.trange(), a.trange());
  BOOST_REQUIRE(aread.shape() == a.shape());
  BOOST_CHECK_EQUAL_COLLECTIONS(aread.begin(), aread.end(), a.begin(), a.end());
  std::remove(archive_file_name);
}

BOOST_AUTO_TEST_CASE(sparse_serialization) {
  char archive_file_name[] = "tmp.XXXXXX";
  make_unique_filename_template(archive_file_name);
  madness::archive::BinaryFstreamOutputArchive oar(archive_file_name);
  b.serialize(oar);

  oar.close();

  madness::archive::BinaryFstreamInputArchive iar(archive_file_name);
  decltype(b) bread;
  bread.serialize(iar);

  BOOST_CHECK_EQUAL(bread.trange(), b.trange());
  BOOST_REQUIRE(bread.shape() == b.shape());
  BOOST_CHECK_EQUAL_COLLECTIONS(bread.begin(), bread.end(), b.begin(), b.end());
  std::remove(archive_file_name);
}

BOOST_AUTO_TEST_CASE(parallel_serialization) {
  const int nio = 1;  // use 1 rank for I/O
  char archive_file_prefix_name[] = "tmp.XXXXXX";
  make_unique_filename_template(archive_file_prefix_name);
  madness::archive::ParallelOutputArchive<> oar(world, archive_file_prefix_name,
                                                nio);
  oar & a;
  oar.close();

  madness::archive::ParallelInputArchive<> iar(world, archive_file_prefix_name,
                                               nio);
  decltype(a) aread;
  aread.load(world, iar);

  BOOST_CHECK_EQUAL(aread.trange(), a.trange());
  BOOST_REQUIRE(aread.shape() == a.shape());
  BOOST_CHECK_EQUAL_COLLECTIONS(aread.begin(), aread.end(), a.begin(), a.end());
  if (world.rank() < nio) {
    std::remove(
        to_parallel_archive_file_name(archive_file_prefix_name, world.rank())
            .c_str());
  }
}

BOOST_AUTO_TEST_CASE(parallel_sparse_serialization) {
  const int nio = 1;  // use 1 rank for 1
  char archive_file_prefix_name[] = "tmp.XXXXXX";
  make_unique_filename_template(archive_file_prefix_name);
  madness::archive::ParallelOutputArchive<> oar(world, archive_file_prefix_name,
                                                nio);
  oar & b;
  oar.close();

  madness::archive::ParallelInputArchive<> iar(world, archive_file_prefix_name,
                                               nio);
  decltype(b) bread;
  bread.load(world, iar);

  BOOST_CHECK_EQUAL(bread.trange(), b.trange());
  BOOST_REQUIRE(bread.shape() == b.shape());
  BOOST_CHECK_EQUAL_COLLECTIONS(bread.begin(), bread.end(), b.begin(), b.end());
  if (world.rank() < nio) {
    std::remove(
        to_parallel_archive_file_name(archive_file_prefix_name, world.rank())
            .c_str());
  }
}

namespace {

/// \return whether \p lhs and \p rhs have the same shape and, at every
/// ordinal, the same tile (checked on every rank, fetching remote tiles)
template <typename Array>
bool same_tiles(const Array& lhs, const Array& rhs) {
  if (lhs.trange() != rhs.trange() || !(lhs.shape() == rhs.shape()))
    return false;
  bool ok = true;
  const auto volume = lhs.trange().tiles_range().volume();
  for (std::size_t ord = 0; ord != volume; ++ord) {
    if (lhs.is_zero(ord)) continue;
    const auto l = lhs.find(ord).get();
    const auto r = rhs.find(ord).get();
    ok = ok && l.range() == r.range() &&
         std::equal(l.begin(), l.end(), r.begin(), r.end());
  }
  return ok;
}

}  // namespace

// An array on a process map other than the default is read back (on the
// default map) with every tile at its own ordinal, from a local or a parallel
// archive. With more than one rank the round-robin map gives each rank, and
// each I/O node, other tiles than the default (blocked) map, so an archive
// that does not record ordinals would put tiles at the wrong ordinals.
BOOST_AUTO_TEST_CASE(serialization_nondefault_pmap) {
  const int nio = std::min(world.size(), 2);
  auto check = [&](const auto& source) {
    using Array = std::decay_t<decltype(source)>;
    char archive_file_name[] = "tmp.XXXXXX";
    make_unique_filename_template(archive_file_name);
    char archive_file_prefix_name[] = "tmp.XXXXXX";
    make_unique_filename_template(archive_file_prefix_name);
    // removes the archives however the check exits
    const ScopedArchiveFiles archive_files(
        archive_file_name, archive_file_prefix_name, nio, world.rank());
    {
      madness::archive::BinaryFstreamOutputArchive oar(archive_file_name);
      source.serialize(oar);
    }
    {
      madness::archive::ParallelOutputArchive<> oar(
          world, archive_file_prefix_name, nio);
      oar & source;
    }

    Array local_read;
    {
      madness::archive::BinaryFstreamInputArchive iar(archive_file_name);
      local_read.serialize(iar);
    }
    world.gop.fence();
    BOOST_CHECK(same_tiles(source, local_read));

    Array parallel_read;
    {
      madness::archive::ParallelInputArchive<> iar(
          world, archive_file_prefix_name, nio);
      parallel_read.load(world, iar);
    }
    BOOST_CHECK(same_tiles(source, parallel_read));
    world.gop.fence();
  };

  // every tile holds its own ordinal, so a misplaced tile is detected
  auto fill = [](auto& array) {
    for (auto it = array.begin(); it != array.end(); ++it)
      *it = typename std::decay_t<decltype(array)>::value_type(
          array.trange().make_tile_range(it.ordinal()), int(it.ordinal()) + 1);
    array.world().gop.fence();
  };
  const auto volume = tr.tiles_range().volume();

  ArrayN dense(world, tr,
               std::make_shared<detail::RoundRobinPmap>(world, volume));
  fill(dense);
  check(dense);

  SpArrayN sparse(world, tr, b.shape(),
                  std::make_shared<detail::RoundRobinPmap>(world, volume));
  fill(sparse);
  check(sparse);
}

// An array is read onto the process map its factory makes, from a local or a
// parallel archive, whatever map the stored array was on; a factory that fails,
// on any rank, or makes a map that does not fit, is rejected on every rank.
// With one rank every map puts every tile on rank 0, so a misplaced tile is
// detected only in the run on more than one rank.
BOOST_AUTO_TEST_CASE(serialization_custom_pmap) {
  const int nio = std::min(world.size(), 2);
  char archive_file_name[] = "tmp.XXXXXX";
  make_unique_filename_template(archive_file_name);
  char archive_file_prefix_name[] = "tmp.XXXXXX";
  make_unique_filename_template(archive_file_prefix_name);
  const ScopedArchiveFiles archive_files(
      archive_file_name, archive_file_prefix_name, nio, world.rank());

  // stored on a round-robin map, read onto a hash map (neither is the
  // default); every tile holds its own ordinal, so a misplaced tile is
  // detected
  const auto volume = b.trange().tiles_range().volume();
  SpArrayN source(world, b.trange(), b.shape(),
                  std::make_shared<detail::RoundRobinPmap>(world, volume));
  for (auto it = source.begin(); it != source.end(); ++it)
    *it = SpArrayN::value_type(source.trange().make_tile_range(it.ordinal()),
                               int(it.ordinal()) + 1);
  world.gop.fence();
  {
    madness::archive::BinaryFstreamOutputArchive oar(archive_file_name);
    source.serialize(oar);
  }
  {
    madness::archive::ParallelOutputArchive<> oar(
        world, archive_file_prefix_name, nio);
    oar & source;
  }

  std::shared_ptr<const SpArrayN::pmap_interface> made;
  const SpArrayN::pmap_factory_type hash_pmap = [&](World& w,
                                                    std::size_t size) {
    made = std::make_shared<detail::HashPmap>(w, size);
    return made;
  };

  SpArrayN local_read;
  {
    madness::archive::BinaryFstreamInputArchive iar(archive_file_name);
    BOOST_REQUIRE_NO_THROW(local_read.deserialize(iar, hash_pmap));
  }
  world.gop.fence();
  BOOST_CHECK(local_read.pmap() == made);
  BOOST_CHECK(same_tiles(source, local_read));

  SpArrayN parallel_read;
  {
    madness::archive::ParallelInputArchive<> iar(world,
                                                 archive_file_prefix_name, nio);
    BOOST_REQUIRE_NO_THROW(parallel_read.load(world, iar, hash_pmap));
  }
  BOOST_CHECK(parallel_read.pmap() == made);
  BOOST_CHECK(same_tiles(source, parallel_read));
  world.gop.fence();

  // a replicated map would leave each tile only on the rank that read it, so
  // it is accepted only on one rank
  const SpArrayN::pmap_factory_type replicated_pmap = [](World& w,
                                                         std::size_t size) {
    return std::make_shared<detail::ReplicatedPmap>(w, size);
  };
  if (world.size() == 1) {
    SpArrayN replicated_read;
    {
      madness::archive::BinaryFstreamInputArchive iar(archive_file_name);
      BOOST_REQUIRE_NO_THROW(replicated_read.deserialize(iar, replicated_pmap));
    }
    world.gop.fence();
    BOOST_CHECK(replicated_read.pmap()->is_replicated());
    BOOST_CHECK(same_tiles(source, replicated_read));
  }

  // factories that fail, as seen by this rank: a map of the wrong size, no
  // map, a throw on rank 0 only, a throw of a type not derived from
  // std::exception on rank 0 only; with more than one rank also a replicated
  // map, and a factory given on rank 0 only
  std::vector<SpArrayN::pmap_factory_type> bad_factories{
      [](World& w, std::size_t size) {
        return std::make_shared<detail::HashPmap>(w, size + 1);
      },
      [](World&, std::size_t) {
        return std::shared_ptr<const SpArrayN::pmap_interface>{};
      },
      [](World& w, std::size_t size) {
        if (w.rank() == 0) throw std::runtime_error("no map for rank 0");
        return std::make_shared<detail::HashPmap>(w, size);
      },
      [](World& w, std::size_t size) {
        if (w.rank() == 0) throw 42;
        return std::make_shared<detail::HashPmap>(w, size);
      }};
  if (world.size() > 1) {
    bad_factories.push_back(replicated_pmap);
    bad_factories.push_back(world.rank() == 0 ? hash_pmap
                                              : SpArrayN::pmap_factory_type{});
  }
  for (std::size_t f = 0; f != bad_factories.size(); ++f) {
    BOOST_TEST_CONTEXT("bad factory " << f) {
      SpArrayN read;
      {
        madness::archive::BinaryFstreamInputArchive iar(archive_file_name);
        BOOST_CHECK_THROW(read.deserialize(iar, bad_factories[f]),
                          TiledArray::Exception);
      }
      {
        madness::archive::ParallelInputArchive<> iar(
            world, archive_file_prefix_name, nio);
        BOOST_CHECK_THROW(read.load(world, iar, bad_factories[f]),
                          TiledArray::Exception);
      }
      world.gop.fence();
    }
  }
}

// Archives written before tiles carried their ordinals, by an array on the
// default process map, are still read.
BOOST_AUTO_TEST_CASE(serialization_legacy_format) {
  const int nio = 1;
  char archive_file_name[] = "tmp.XXXXXX";
  make_unique_filename_template(archive_file_name);
  char archive_file_prefix_name[] = "tmp.XXXXXX";
  make_unique_filename_template(archive_file_prefix_name);
  const ScopedArchiveFiles archive_files(
      archive_file_name, archive_file_prefix_name, nio, world.rank());

  // the legacy local format: the local tiles in iteration order, after the
  // static type of the pmap pointer
  {
    madness::archive::BinaryFstreamOutputArchive oar(archive_file_name);
    oar& typeid(b).hash_code() & world.size() & world.rank() & b.trange() &
        b.shape() & typeid(b.pmap().get()).hash_code();
    int64_t count = 0;
    for (auto it = b.begin(); it != b.end(); ++it) ++count;
    oar & count;
    for (auto it = b.begin(); it != b.end(); ++it) oar & it->get();
  }
  // the legacy parallel format, one I/O node: all nonzero tiles in ordinal
  // order
  {
    madness::archive::ParallelOutputArchive<> oar(
        world, archive_file_prefix_name, nio);
    if (oar.is_io_node()) {
      auto& localar = oar.local_archive();
      localar& typeid(b).hash_code() & oar.num_io_clients() & b.trange() &
          b.shape();
      const auto volume = b.trange().tiles_range().volume();
      int64_t count = 0;
      for (std::size_t ord = 0; ord != volume; ++ord)
        if (!b.is_zero(ord)) ++count;
      localar & count;
      for (std::size_t ord = 0; ord != volume; ++ord)
        if (!b.is_zero(ord)) localar & b.find(ord).get();
    }
  }
  world.gop.fence();

  decltype(b) local_read;
  {
    madness::archive::BinaryFstreamInputArchive iar(archive_file_name);
    BOOST_REQUIRE_NO_THROW(local_read.serialize(iar));
  }
  world.gop.fence();
  BOOST_CHECK(same_tiles(b, local_read));

  decltype(b) parallel_read;
  {
    madness::archive::ParallelInputArchive<> iar(world,
                                                 archive_file_prefix_name, nio);
    BOOST_REQUIRE_NO_THROW(parallel_read.load(world, iar));
  }
  BOOST_CHECK(same_tiles(b, parallel_read));
  world.gop.fence();

  // ... also onto a map other than the default
  const decltype(b)::pmap_factory_type round_robin = [](World& w,
                                                        std::size_t size) {
    return std::make_shared<detail::RoundRobinPmap>(w, size);
  };
  decltype(b) local_read_rr;
  {
    madness::archive::BinaryFstreamInputArchive iar(archive_file_name);
    BOOST_REQUIRE_NO_THROW(local_read_rr.deserialize(iar, round_robin));
  }
  world.gop.fence();
  BOOST_CHECK(same_tiles(b, local_read_rr));

  decltype(b) parallel_read_rr;
  {
    madness::archive::ParallelInputArchive<> iar(world,
                                                 archive_file_prefix_name, nio);
    BOOST_REQUIRE_NO_THROW(parallel_read_rr.load(world, iar, round_robin));
  }
  BOOST_CHECK(same_tiles(b, parallel_read_rr));
  world.gop.fence();
}

namespace {

/// a tile of \p array to write at ordinal \p ord : the array's tile if \p ord
/// names a nonzero tile of it, a tile of zeros otherwise
template <typename Array>
typename Array::value_type archived_tile(const Array& array, int64_t ord) {
  const auto volume = array.trange().tiles_range().volume();
  if (ord >= 0 && std::size_t(ord) < volume && !array.is_zero(ord))
    return array.find(ord).get();
  return typename Array::value_type(array.trange().make_tile_range(0), 0);
}

/// writes \p ordinals and their tiles (see archived_tile) after the header
template <typename Archive, typename Array>
void write_archived_tiles(Archive& ar, const Array& array,
                          const std::vector<int64_t>& ordinals) {
  ar& int64_t(ordinals.size());
  for (const auto ord : ordinals) ar & ord;
  for (const auto ord : ordinals) ar& archived_tile(array, ord);
}

/// writes this rank's file of a local archive of \p array in the layout of
/// format \p version (>= 1), with the tiles at \p ordinals
template <typename Array>
void write_local_archive(const char* file_name, const Array& array,
                         std::int32_t version,
                         const std::vector<int64_t>& ordinals) {
  auto& world = array.world();
  madness::archive::BinaryFstreamOutputArchive oar(file_name);
  oar& typeid(array).hash_code() & ProcessID(-world.size()) & world.rank() &
      version & array.trange() & array.shape();
  write_archived_tiles(oar, array, ordinals);
}

/// writes a parallel archive of \p array in the layout of format \p version
/// (>= 1); I/O node \p n writes the tiles at \p ordinals_of(n)
template <typename Array, typename F>
void write_parallel_archive(const char* prefix, int nio, const Array& array,
                            std::int32_t version, F&& ordinals_of) {
  auto& world = array.world();
  madness::archive::ParallelOutputArchive<> oar(world, prefix, nio);
  if (oar.is_io_node()) {
    auto& localar = oar.local_archive();
    localar& typeid(array).hash_code() & int(-oar.num_io_clients()) & version &
        array.trange() & array.shape();
    write_archived_tiles(localar, array, ordinals_of(world.rank()));
  }
}

}  // namespace

// Archives that are corrupt, or of an unsupported format version, are
// rejected on every rank, however few of the ranks (or I/O nodes) read the
// faulty part, and before any tile is set.
BOOST_AUTO_TEST_CASE(serialization_rejects_corrupt_archives) {
  const int nio = std::min(world.size(), 2);
  char archive_file_name[] = "tmp.XXXXXX";
  make_unique_filename_template(archive_file_name);
  char archive_file_prefix_name[] = "tmp.XXXXXX";
  make_unique_filename_template(archive_file_prefix_name);
  const ScopedArchiveFiles archive_files(
      archive_file_name, archive_file_prefix_name, nio, world.rank());

  const auto volume = int64_t(b.trange().tiles_range().volume());
  std::vector<int64_t> nonzero;
  int64_t a_zero_tile = -1;
  for (int64_t ord = 0; ord != volume; ++ord) {
    if (b.is_zero(ord))
      a_zero_tile = ord;
    else
      nonzero.push_back(ord);
  }
  BOOST_REQUIRE(a_zero_tile >= 0);
  // a partition of the nonzero tiles into nparts parts, each nonempty
  BOOST_REQUIRE(nonzero.size() >= std::size_t(std::max(world.size(), nio)));
  auto part = [&](int p, int nparts) {
    std::vector<int64_t> result;
    for (std::size_t i = p; i < nonzero.size(); i += nparts)
      result.push_back(nonzero[i]);
    return result;
  };

  // the faults, applied to the tiles of part 0; the cross-part duplicate
  // needs a second part to put it in
  enum class Fault {
    none,
    out_of_range,
    zero_tile,
    duplicate,
    missing,
    duplicate_across,
    bad_version
  };
  // \return the tiles of part p of nparts, with fault applied
  auto faulty_part = [&](Fault fault, int p, int nparts) {
    auto ordinals = part(p, nparts);
    if (p == 0) {
      switch (fault) {
        case Fault::out_of_range:
          ordinals.push_back(volume);
          break;
        case Fault::zero_tile:
          ordinals.push_back(a_zero_tile);
          break;
        case Fault::duplicate:
          ordinals.push_back(ordinals.front());
          break;
        case Fault::missing:
          ordinals.pop_back();
          break;
        default:
          break;
      }
    }
    // part 1 replaces one of its tiles by one of part 0: as many tiles in
    // all, but one of them twice and one not at all
    if (fault == Fault::duplicate_across && p == 1)
      ordinals.front() = part(0, nparts).front();
    return ordinals;
  };
  auto version_of = [](Fault fault, int p) -> std::int32_t {
    return fault == Fault::bad_version && p == 0 ? 2 : 1;
  };

  for (const auto fault :
       {Fault::none, Fault::out_of_range, Fault::zero_tile, Fault::duplicate,
        Fault::missing, Fault::duplicate_across, Fault::bad_version}) {
    BOOST_TEST_CONTEXT("fault " << int(fault)) {
      const bool expect_throw =
          fault != Fault::none &&
          (fault != Fault::duplicate_across || world.size() > 1);
      write_local_archive(archive_file_name, b, version_of(fault, world.rank()),
                          faulty_part(fault, world.rank(), world.size()));
      decltype(b) local_read;
      {
        madness::archive::BinaryFstreamInputArchive iar(archive_file_name);
        if (expect_throw)
          BOOST_CHECK_THROW(local_read.serialize(iar), TiledArray::Exception);
        else
          BOOST_CHECK_NO_THROW(local_read.serialize(iar));
      }
      world.gop.fence();
      if (!expect_throw) BOOST_CHECK(same_tiles(b, local_read));

      const bool expect_parallel_throw =
          fault != Fault::none && (fault != Fault::duplicate_across || nio > 1);
      write_parallel_archive(
          archive_file_prefix_name, nio, b, version_of(fault, world.rank()),
          [&](int io_node) { return faulty_part(fault, io_node, nio); });
      world.gop.fence();
      decltype(b) parallel_read;
      {
        madness::archive::ParallelInputArchive<> iar(
            world, archive_file_prefix_name, nio);
        if (expect_parallel_throw)
          BOOST_CHECK_THROW(parallel_read.load(world, iar),
                            TiledArray::Exception);
        else
          BOOST_CHECK_NO_THROW(parallel_read.load(world, iar));
      }
      if (!expect_parallel_throw) BOOST_CHECK(same_tiles(b, parallel_read));
      world.gop.fence();
    }
  }
}

// An array saved under one sparse threshold and read back under another must
// keep its tiles: the shape carries the threshold its norms were screened with.
BOOST_AUTO_TEST_CASE(sparse_serialization_threshold_mismatch) {
  using Shape = SparseShape<float>;

  // written under a low threshold, with a tile the reader's higher threshold
  // would screen out
  const test::ScopedSparseThreshold<float> threshold(1.0e-8f, world);
  TiledRange trange{{0, 2, 4}, {0, 3, 6}};
  Tensor<float> norms(trange.tiles_range(), 0.0f);
  norms(0, 0) = 1.0e-3f;
  norms(1, 1) = 1.0f;
  SpArrayN c(world, trange, Shape(norms, trange, /*do_not_scale=*/true));
  c.fill(1);
  world.gop.fence();
  BOOST_REQUIRE(!c.is_zero({0, 0}));

  char archive_file_name[] = "tmp.XXXXXX";
  make_unique_filename_template(archive_file_name);
  char archive_file_prefix_name[] = "tmp.XXXXXX";
  make_unique_filename_template(archive_file_prefix_name);
  const int nio = 1;
  // removes the archives however the test exits
  const ScopedArchiveFiles archive_files(
      archive_file_name, archive_file_prefix_name, nio, world.rank());
  {
    madness::archive::BinaryFstreamOutputArchive oar(archive_file_name);
    c.serialize(oar);
  }
  {
    madness::archive::ParallelOutputArchive<> oar(
        world, archive_file_prefix_name, nio);
    oar & c;
  }

  threshold.set(1.0e-2f);
  for (int parallel = 0; parallel != 2; ++parallel) {
    decltype(c) cread;
    if (parallel) {
      madness::archive::ParallelInputArchive<> iar(
          world, archive_file_prefix_name, nio);
      BOOST_REQUIRE_NO_THROW(cread.load(world, iar));
    } else {
      madness::archive::BinaryFstreamInputArchive iar(archive_file_name);
      BOOST_REQUIRE_NO_THROW(cread.serialize(iar));
    }
    BOOST_CHECK_EQUAL(cread.shape().init_threshold(), 1.0e-8f);
    BOOST_CHECK(!cread.is_zero({0, 0}));
    BOOST_REQUIRE(cread.shape() == c.shape());
    BOOST_CHECK_EQUAL_COLLECTIONS(cread.begin(), cread.end(), c.begin(),
                                  c.end());
  }
}

BOOST_AUTO_TEST_CASE(issue_225) {
  TiledRange1 TR0{0, 3, 8, 10};
  TiledRange1 TR1{0, 4, 7, 10};
  TiledRange TR{TR0, TR1};
  Tensor<float> shape_tensor(TR.tiles_range(), 0.0);
  shape_tensor(0, 0) = 1.0;
  shape_tensor(0, 1) = 1.0;
  shape_tensor(1, 1) = 1.0;
  shape_tensor(2, 2) = 1.0;
  SparseShape<float> shape(shape_tensor, TR);
  TSpArrayD S(world, TR, shape);
  TSpArrayD St;
  S.fill(1.0);

  char archive_file_name[] = "tmp.XXXXXX";
  make_unique_filename_template(archive_file_name);
  madness::archive::BinaryFstreamOutputArchive oar(archive_file_name);
  St("i,j") = S("j,i");
  BOOST_REQUIRE_NO_THROW(oar & S);
  BOOST_REQUIRE_NO_THROW(oar & St);
  oar.close();

  madness::archive::BinaryFstreamInputArchive iar(archive_file_name);
  decltype(S) S_read;
  decltype(St) St_read;
  iar & S_read & St_read;

  BOOST_CHECK_EQUAL(S_read.trange(), S.trange());
  BOOST_REQUIRE(S_read.shape() == S.shape());
  BOOST_CHECK_EQUAL_COLLECTIONS(S_read.begin(), S_read.end(), S.begin(),
                                S.end());
  BOOST_CHECK_EQUAL(St_read.trange(), St.trange());
  BOOST_REQUIRE(St_read.shape() == St.shape());
  BOOST_CHECK_EQUAL_COLLECTIONS(St_read.begin(), St_read.end(), St.begin(),
                                St.end());
  std::remove(archive_file_name);
}

BOOST_AUTO_TEST_CASE(rebind) {
  static_assert(
      std::is_same_v<typename ArrayN::template rebind_t<TensorD>, TArrayD>);
  static_assert(
      std::is_same_v<typename ArrayN::template rebind_numeric_t<double>,
                     TArrayD>);
  static_assert(
      std::is_same_v<typename SpArrayN::template rebind_t<TensorD>, TSpArrayD>);
  static_assert(
      std::is_same_v<typename SpArrayN::template rebind_numeric_t<double>,
                     TSpArrayD>);
  static_assert(std::is_same_v<TiledArray::detail::real_t<TArrayZ>, TArrayD>);
  static_assert(
      std::is_same_v<TiledArray::detail::complex_t<TArrayD>, TArrayZ>);
  static_assert(
      std::is_same_v<TiledArray::detail::real_t<TSpArrayZ>, TSpArrayD>);
  static_assert(
      std::is_same_v<TiledArray::detail::complex_t<TSpArrayD>, TSpArrayZ>);

  // DistArray of Tensors
  using SpArrayTD = DistArray<Tensor<TensorD>, SparsePolicy>;
  using SpArrayTZ = DistArray<Tensor<TensorZ>, SparsePolicy>;
  static_assert(std::is_same_v<typename SpArrayTD::template rebind_t<TensorZ>,
                               TSpArrayZ>);
  static_assert(
      std::is_same_v<
          typename SpArrayTD::template rebind_numeric_t<std::complex<double>>,
          SpArrayTZ>);
  static_assert(
      std::is_same_v<TiledArray::detail::real_t<SpArrayTZ>, SpArrayTD>);
  static_assert(
      std::is_same_v<TiledArray::detail::complex_t<SpArrayTD>, SpArrayTZ>);
}

BOOST_AUTO_TEST_CASE(volume) {
  using T = Tensor<double>;
  using ToT = Tensor<T>;
  using Policy = SparsePolicy;
  using ArrayToT = DistArray<ToT, Policy>;

  size_t constexpr nrows = 3;
  size_t constexpr ncols = 4;
  TiledRange const trange({{0, 2, 5, 7}, {0, 5, 7, 10, 12}});
  TA_ASSERT(trange.tiles_range().extent().at(0) == nrows &&
                trange.tiles_range().extent().at(1) == ncols,
            "Following code depends on this condition.");

  // this Range is used to construct all inner tensors of the tile with
  // tile index @c tix.
  auto inner_dims = [nrows, ncols](Range::index_type const& tix) -> Range {
    static std::array<size_t, nrows> const rows{7, 8, 9};
    static std::array<size_t, ncols> const cols{7, 8, 9, 10};

    TA_ASSERT(tix.size() == 2, "Only rank-2 tensor expected.");
    return Range({rows[tix.at(0) % nrows], cols[tix.at(1) % ncols]});
  };

  // let's make all 'diagonal' tiles zero
  auto zero_tile = [](Range::index_type const& tix) -> bool {
    return tix.at(0) == tix.at(1);
  };

  auto make_tile = [inner_dims, zero_tile, &trange](auto& tile,
                                                    auto const& rng) {
    auto&& tix = trange.element_to_tile(rng.lobound());
    if (zero_tile(tix))
      return 0.;
    else {
      tile = ToT(rng, [inner_rng = inner_dims(tix)](auto&&) {
        return T(inner_rng, 0.1);
      });
      return tile.norm();
    }
  };

  auto& world = get_default_world();
  auto array = make_array<ArrayToT>(world, trange, make_tile);

  // manually compute the volume of array
  size_t vol = 0;
  for (auto&& tix : trange.tiles_range())
    if (!zero_tile(tix))
      vol += trange.tile(tix).volume() * inner_dims(tix).volume();

  BOOST_REQUIRE(vol == TA::volume(array));
}

BOOST_AUTO_TEST_CASE(reduction) {
  using Numeric = double;
  using T = Tensor<Numeric>;
  using ToT = Tensor<T>;
  using Policy = SparsePolicy;
  using ArrayToT = DistArray<ToT, Policy>;

  auto unit_T = [](Range const& rng) { return T(rng, Numeric{1}); };

  auto unit_ToT = [unit_T](Range const& rngo, Range const& rngi) {
    return ToT(rngo, unit_T(rngi));
  };

  size_t constexpr nrows = 3;
  size_t constexpr ncols = 4;
  TiledRange const trange({{0, 2, 5, 7}, {0, 5, 7, 10, 12}});
  TA_ASSERT(trange.tiles_range().extent().at(0) == nrows &&
                trange.tiles_range().extent().at(1) == ncols,
            "Following code depends on this condition.");

  // this Range is used to construct all inner tensors of the tile with
  // tile index @c tix.
  auto inner_dims = [nrows, ncols](Range::index_type const& tix) -> Range {
    static std::array<size_t, nrows> const rows{7, 8, 9};
    static std::array<size_t, ncols> const cols{7, 8, 9, 10};

    TA_ASSERT(tix.size() == 2, "Only rank-2 tensor expected.");
    return Range({rows[tix.at(0) % nrows], cols[tix.at(1) % ncols]});
  };

  // let's make all 'diagonal' tiles zero
  auto zero_tile = [](Range::index_type const& tix) -> bool {
    return tix.at(0) == tix.at(1);
  };

  auto make_tile = [inner_dims,  //
                    zero_tile,   //
                    &trange,     //
                    unit_ToT](auto& tile, auto const& rng) {
    auto&& tix = trange.element_to_tile(rng.lobound());
    if (zero_tile(tix))
      return 0.;
    else {
      tile = unit_ToT(rng, inner_dims(tix));
      return tile.norm();
    }
  };

  auto& world = get_default_world();

  // all non-zero inner tensors of this ToT array are unit (ie all
  // inner tensors' elements are 1.)
  auto array = make_array<ArrayToT>(world, trange, make_tile);

  // since all inner tensors are filled with 1.
  double array_norm = std::sqrt(TA::volume(array));

  BOOST_REQUIRE(array_norm == TA::norm2(array));
  BOOST_REQUIRE(array_norm = std::sqrt(TA::dot(array, array)));
}

BOOST_AUTO_TEST_CASE(size_of) {
  using Numeric = double;
  using T = Tensor<Numeric>;
  using ToT = Tensor<T>;
  using Policy = SparsePolicy;
  using ArrayToT = DistArray<ToT, Policy>;

  auto unit_T = [](Range const& rng) { return T(rng, Numeric{1}); };

  auto unit_ToT = [unit_T](Range const& rngo, Range const& rngi) {
    return ToT(rngo, unit_T(rngi));
  };

  size_t constexpr nrows = 3;
  size_t constexpr ncols = 4;
  TiledRange const trange({{0, 2, 5, 7}, {0, 5, 7, 10, 12}});
  TA_ASSERT(trange.tiles_range().extent().at(0) == nrows &&
                trange.tiles_range().extent().at(1) == ncols,
            "Following code depends on this condition.");

  // this Range is used to construct all inner tensors of the tile with
  // tile index @c tix.
  auto inner_dims = [nrows, ncols](Range::index_type const& tix) -> Range {
    static std::array<size_t, nrows> const rows{7, 8, 9};
    static std::array<size_t, ncols> const cols{7, 8, 9, 10};

    TA_ASSERT(tix.size() == 2, "Only rank-2 tensor expected.");
    return Range({rows[tix.at(0) % nrows], cols[tix.at(1) % ncols]});
  };

  // let's make all 'diagonal' tiles zero
  auto zero_tile = [](Range::index_type const& tix) -> bool {
    return tix.at(0) == tix.at(1);
  };

  auto make_tile = [inner_dims,  //
                    zero_tile,   //
                    &trange,     //
                    unit_ToT](auto& tile, auto const& rng) {
    auto&& tix = trange.element_to_tile(rng.lobound());
    if (zero_tile(tix))
      return 0.;
    else {
      tile = unit_ToT(rng, inner_dims(tix));
      return tile.norm();
    }
  };

  auto& world = get_default_world();

  // all non-zero inner tensors of this ToT array are unit (ie all
  // inner tensors' elements are 1.)
  auto array = make_array<ArrayToT>(world, trange, make_tile);

  auto sz0 = TiledArray::size_of<MemorySpace::Host>(array);
  world.gop.sum(sz0);
  const auto sz0_expected =
      /* size on 1 rank */ 56728 +
      /* size of shape on ranks 1 ... N-1 */ (world.size() - 1) *
          TiledArray::size_of<MemorySpace::Host>(array.shape());
  BOOST_REQUIRE(sz0 == sz0_expected);
}

BOOST_AUTO_TEST_CASE(live_storage_size_in_world) {
  using T = Tensor<double>;
  using ToT = Tensor<T>;
  using Policy = SparsePolicy;
  using ArrayT = DistArray<T, Policy>;
  using ArrayToT = DistArray<ToT, Policy>;

  auto& world = get_default_world();
  world.gop.fence();

  // arrays from earlier test cases may still be registered (destruction is
  // deferred to the next fence), so measure a baseline and compare deltas
  auto const base_T = TiledArray::size_of_live_distarray_storage<ArrayT>(world);
  auto const base_ToT =
      TiledArray::size_of_live_distarray_storage<ArrayToT>(world);

  TiledRange const trange({{0, 2, 5, 7}, {0, 5, 7, 10, 12}});

  // two distinct regular arrays
  auto a1 = make_array<ArrayT>(world, trange, [](T& tile, Range const& rng) {
    tile = T(rng, 1.0);
    return tile.norm();
  });
  auto a2 = make_array<ArrayT>(world, trange, [](T& tile, Range const& rng) {
    tile = T(rng, 2.0);
    return tile.norm();
  });
  // shallow copy: shares a1's storage WorldObject, must NOT be double-counted
  ArrayT a1_copy = a1;
  BOOST_REQUIRE(a1_copy.trange() == a1.trange());  // keep a1_copy alive & used

  world.gop.fence();

  // per-array local tile-data bytes = size_of(array) - size_of(shape); the
  // storage walk reports tile data only, so subtract the shape from the
  // handle-based full-array size_of
  auto tiles_only = [](ArrayT const& a) {
    return TiledArray::size_of<MemorySpace::Host>(a) -
           TiledArray::size_of<MemorySpace::Host>(a.shape());
  };

  // the storage walk counts each distinct DistributedStorage once: a1 + a2,
  // NOT a1 + a2 + a1_copy
  auto const expected_T = tiles_only(a1) + tiles_only(a2);
  auto const got_T =
      TiledArray::size_of_live_distarray_storage<ArrayT>(world) - base_T;
  BOOST_CHECK_EQUAL(got_T, expected_T);

  // the ToT-typed walk must not pick up the regular (T) arrays
  auto const got_ToT_delta =
      TiledArray::size_of_live_distarray_storage<ArrayToT>(world) - base_ToT;
  BOOST_CHECK_EQUAL(got_ToT_delta, 0u);

  // variadic matrix: one world (one row), two types (two columns)
  auto const mat = TiledArray::size_of_live_distarrays_storage<
      MemorySpace::Host, ArrayT, ArrayToT>(std::vector<World*>{&world});
  BOOST_REQUIRE_EQUAL(mat.size(), 1u);
  BOOST_CHECK_EQUAL(mat[0][0],
                    TiledArray::size_of_live_distarray_storage<ArrayT>(world));
  BOOST_CHECK_EQUAL(
      mat[0][1], TiledArray::size_of_live_distarray_storage<ArrayToT>(world));

  world.gop.fence();
}

// an array that the deferred cleanup of a fence destroys as a side effect, by
// destroying an object that owns it, may still be held on another rank until
// the next fence: it is deleted only once every rank has dropped it, as when
// destroyed elsewhere
BOOST_AUTO_TEST_CASE(deleted_by_deferred_cleanup_while_held_elsewhere) {
  using ArrayT = DistArray<Tensor<double>, DensePolicy>;
  auto& world = get_default_world();
  world.gop.fence();

  const TiledRange trange({{0, 2, 5, 7}, {0, 5, 7, 10, 12}});
  struct Owner {
    ArrayT array;
  };
  ArrayT held_on_rank0;
  {
    ArrayT array(world, trange);
    array.fill(3.0);
    world.gop.fence();
    if (world.rank() == 0) held_on_rank0 = array;
    auto owner = std::make_shared<Owner>(Owner{std::move(array)});
    madness::detail::deferred_cleanup(world, owner);
  }
  // destroys the owner, hence (except on rank 0) the last reference to array
  world.gop.fence();

  // rank 0 fetches the tiles of the other ranks; like any array, it must be
  // dropped on every rank before the next fence
  if (world.rank() == 0) {
    for (std::size_t ord = 0; ord != trange.tiles_range().volume(); ++ord) {
      const auto tile = held_on_rank0.find(ord).get();
      BOOST_CHECK_EQUAL(tile.range(), trange.make_tile_range(ord));
      for (const auto& element : tile) BOOST_CHECK_EQUAL(element, 3.0);
    }
    held_on_rank0 = ArrayT();
  }
  world.gop.fence();
}

BOOST_FIXTURE_TEST_CASE(fill_zero_sparse, ArrayFixture) {
  // construct a sparse array with some non-zero tiles and fill it
  SpArrayN as(world, tr, TiledArray::SparseShape<float>(shape_tensor, tr));
  as.fill(1);
  BOOST_CHECK_GT(as.shape().nnz(), 0);

  // fill with zero should result in an empty array (no tiles)
  as.fill(0);
  BOOST_CHECK_EQUAL(as.shape().nnz(), 0);
  BOOST_CHECK(as.begin() == as.end());
}

BOOST_AUTO_TEST_SUITE_END()
