#include "instantiate.hpp"

template <bool SmallBuffers, bool CombineStats, bool AllocationFailureTerminates, bool PsiVm, bool VmSerialization, std::uint64_t TableSharing, std::uint32_t Machinery, std::uint64_t PayloadsAndTuning, bool CheckBulkContexts>
int const frsr::roaring::detail::library_configuration<SmallBuffers, CombineStats, AllocationFailureTerminates, PsiVm, VmSerialization, TableSharing, Machinery, PayloadsAndTuning, CheckBulkContexts>::witness{ 0 };

template struct frsr::roaring::detail::library_configuration<FRSR_ROARING_LIBRARY_CONFIGURATION_ARGUMENTS>;
