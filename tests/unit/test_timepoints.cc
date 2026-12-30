// Unit tests for the by-timepoint matrix cache of EM_matrix_base
// (src/hsm/em_matrix_base.h).
//
// Built and run by 'make test'. Prints one line per failed check and a
// summary; exits with status 1 if any check failed.

#include <iostream>
#include <vector>

#include "hsm/em_matrix.h"
#include "irrev/irrev_em_matrix.h"

namespace {

int checks = 0;
int failures = 0;

void report (bool ok, const char* expr, const char* file, int line)
{
  ++checks;
  if (!ok)
    {
      ++failures;
      std::cerr << "not ok - " << file << ':' << line << ": " << expr << '\n';
    }
}

#define CHECK(expr) report ((expr), #expr, __FILE__, __LINE__)

typedef EM_matrix_base::Timepoint_data Timepoint_data;

// Exact comparison: the same arithmetic on the same eigensystem gives the
// same bits, however the cache came to be filled.
bool same (const Timepoint_data& a, const Timepoint_data& b, int m)
{
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < m; ++j)
      if (a.M(i,j) != b.M(i,j) || a.P(i,j) != b.P(i,j) || a.J(i,j) != b.J(i,j))
	return false;
  return true;
}

// A 4-state model: X_ij = scale * pi_j, times a transition bias, which keeps it
// reversible, and a cyclic one, which does not.
void set_rates (EM_matrix_base& hsm, double scale, double cyclic)
{
  const double pi[4] = { .1, .2, .3, .4 };
  for (int i = 0; i < 4; ++i)
    {
      hsm.pi[i] = pi[i];
      double exit_rate = 0;
      for (int j = 0; j < 4; ++j)
	if (j != i)
	  exit_rate += hsm.X[0](i,j) = scale * pi[j] * ((i + j) % 2 ? 1. : 3.) * (j == (i + 1) % 4 ? 1. + cyclic : 1.);
      hsm.X[0](i,i) = -exit_rate;
    }
  hsm.update();
}

const double times[] = { 0., .003, .1, .25, .8, 1.7, 5. };
const int n_times = sizeof (times) / sizeof (times[0]);

// Looked up one by one, timepoints hold what update() computes for all of them
// together.
template <class Matrix_type>
void test_lookup_matches_update (double cyclic)
{
  Matrix_type hsm (1, 4);
  set_rates (hsm, 1., cyclic);
  std::vector<Timepoint_data> looked_up;
  for (int t = 0; t < n_times; ++t)
    looked_up.push_back (hsm.timepoint_data (times[t]));
  CHECK ((int) hsm.timepoint_cache.size() == n_times);

  hsm.update_timepoint_cache();
  for (int t = 0; t < n_times; ++t)
    CHECK (same (hsm.timepoint_data (times[t]), looked_up[t], 4));
}

// A lookup computes its own timepoint and leaves the others alone, so that
// filling the cache costs the same per timepoint however many there are.
template <class Matrix_type>
void test_lookup_computes_one (double cyclic)
{
  Matrix_type hsm (1, 4);
  set_rates (hsm, 1., cyclic);
  const Timepoint_data& first = hsm.timepoint_data (times[2]);
  const double marker = 12345.;
  ((Timepoint_data&) first).M(0,0) = marker;
  hsm.timepoint_data (times[3]);
  CHECK (first.M(0,0) == marker);
  CHECK (&first == &hsm.timepoint_data (times[2]));
}

// update() refreshes every timepoint already looked up.
template <class Matrix_type>
void test_update_refreshes (double cyclic)
{
  Matrix_type hsm (1, 4), fresh (1, 4);
  set_rates (hsm, 1., cyclic);
  for (int t = 0; t < n_times; ++t)
    hsm.timepoint_data (times[t]);
  const Timepoint_data before = hsm.timepoint_data (times[4]);
  set_rates (hsm, 2., cyclic);
  set_rates (fresh, 2., cyclic);
  CHECK (!same (hsm.timepoint_data (times[4]), before, 4));
  for (int t = 0; t < n_times; ++t)
    CHECK (same (hsm.timepoint_data (times[t]), fresh.timepoint_data (times[t]), 4));
}

// Timepoint 10 is time 0.1 at a resolution of 0.01 and time 0.001 at 0.0001:
// a change of resolution must not serve the one for the other.
template <class Matrix_type>
void test_resolution_change (double cyclic)
{
  Matrix_type hsm (1, 4), fresh (1, 4);
  set_rates (hsm, 1., cyclic);
  set_rates (fresh, 1., cyclic);
  hsm.set_timepoint_res (.01);
  const Timepoint_data coarse = hsm.timepoint_data (.1);
  hsm.set_timepoint_res (.0001);
  fresh.set_timepoint_res (.0001);
  CHECK (hsm.discrete_time (.001) == 10);
  CHECK (same (hsm.timepoint_data (.001), fresh.timepoint_data (.001), 4));
  CHECK (!same (hsm.timepoint_data (.001), coarse, 4));

  // setting the resolution it already has keeps the cache
  const int cached = hsm.timepoint_cache.size();
  hsm.set_timepoint_res (.0001);
  CHECK (cached > 0 && (int) hsm.timepoint_cache.size() == cached);
}

// cyclic: how far the rates are from reversible (see set_rates)
template <class Matrix_type>
void test_all (double cyclic)
{
  test_lookup_matches_update<Matrix_type> (cyclic);
  test_lookup_computes_one<Matrix_type> (cyclic);
  test_update_refreshes<Matrix_type> (cyclic);
  test_resolution_change<Matrix_type> (cyclic);
}

}  // namespace

int main (void)
{
  test_all<EM_matrix> (0.);
  test_all<Irrev_EM_matrix> (.5);

  std::cout << (failures ? "FAILED " : "ok - ") << checks << " checks";
  if (failures)
    std::cout << ", " << failures << " failed";
  std::cout << '\n';
  return failures ? 1 : 0;
}
