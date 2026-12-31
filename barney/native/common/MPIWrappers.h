// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "barney/native/common/barney-common.h"
#ifndef BARNEY_MPI
# pragma error(FATAL "should not include mpi.h unless from barney_mpi")
#endif
#include <mpi.h>
#include <stdexcept>

#define BN_MPI_CALL(fctCall)                                            \
  { int rc = MPI_##fctCall; if (rc != MPI_SUCCESS) throw native::Exception(__PRETTY_FUNCTION__,rc); }
    
namespace BARNEY_NS {
  namespace native {

    inline std::string mpiErrorString(int rc)
    {
      char s[MPI_MAX_ERROR_STRING];
      memset(s,0,MPI_MAX_ERROR_STRING);
      int len = MPI_MAX_ERROR_STRING;
      MPI_Error_string(rc,s,&len);
      return s;
    }
    struct Exception : public std::runtime_error {
      Exception(const std::string &where, int rc)
        : std::runtime_error("#barney.mpi (@"+where+") : " + mpiErrorString(rc))
      {}
    };
    
    void init(int &ac, char **av);
    void finalize();
    
    struct Comm {
      Comm(MPI_Comm comm=MPI_COMM_NULL);

      /*! equivalent of MPI_Comm_split - splits this comm into
          possibly multiple comms, each one containing exactly those
          former ranks of the same color. E.g. split(old.rank > 0)
          would have rank 0 get a communicator that contains only
          itself, and all others get a communicator that contains all
          other former ranks */
      Comm split(int color) const;
      
      inline operator MPI_Comm() { return comm; }
      void  assertValid() const;
      int   allReduceMax(int value) const;
      int   allReduceMin(int value) const;
      float allReduceMax(float value) const;
      float allReduceMin(float value) const;
      vec3f allReduceMax(vec3f value) const;
      vec3f allReduceMin(vec3f value) const;
      int   allReduceAdd(int value) const;
      uint32_t allReduceOr(uint32_t value) const;
      float allReduceAdd(float value) const;
      void barrier() const;

      /*! free/close this communicator */
      void free();

      void allGather(int *allValues, int myValue);
      void allGather(int *allValues, const int *myValues, int numMyValues);
      void allGather(void *allValues, const void *myValues,
                     int numMyValues, size_t sizeOfValue) const;
      
      /*! master-side of a gather where clietn gathers a fixed number
          of itmes from each rank */
      template<typename T>
      void masterGather(// where we'll receive into - for ALL ranks
                        T *recvBuffer,
                        // what we're sending (this rank's data only)
                        const T *sendBuffer, int numItemsSentOnEachRank);
      /*! client-side of a gather where each client send a fixed number
          of items to the master */
      template<typename T>
      void masterGather(// what we're sending (this rank's data only)
                        const T *sendBuffer, int numItemsSentOnEachRank);

      template<typename T>
      void recv(int fromRank, int tag,
                T *buffer, int numItems, MPI_Request &req);

      template<typename T>
      void send(int fromRank, int tag,
                const T *buffer, int numItems, MPI_Request &req);

      void wait(MPI_Request &req)
      {
        BN_MPI_CALL(Wait(&req,MPI_STATUS_IGNORE));
      }

      /*! master's send side of broadcast - must be done on rank 0,
          and matched by bc_recv on all workers */
      void bc_send(const void *ptr, size_t numBytes);
      
      /*! receive side of a broadcast - must be called on all ranks >
          0, and match a bc_send on rank 0 */
      void bc_recv(void *ptr, size_t numBytes);

      int rank = -1, size = -1;
      MPI_Comm comm = MPI_COMM_NULL;
    };
    
    template<typename T>
    inline void Comm::recv(int fromRank, int tag,
                                  T *buffer, int numItems, MPI_Request &req)
    {
      // BN_MPI_CALL(Recv(buffer,numItems*sizeof(T),MPI_BYTE,
      //                  fromRank,tag,comm,MPI_STATUS_IGNORE),
      //             "Irecv");
      BN_MPI_CALL(Irecv(buffer,
                        numItems*sizeof(T),MPI_BYTE,
                        // 1,MPI_INT,
                        fromRank,0x123+tag,comm,&req));
    }
    
    template<typename T>
    inline void Comm::send(int toRank, int tag,
                           const T *buffer, int numItems, MPI_Request &req)
    {
      // BN_MPI_CALL(Send(buffer,numItems*sizeof(T),MPI_BYTE,
      //                  toRank,tag,comm),
      //             "Isend");
      assert(toRank >= 0);
      assert(toRank < size);
      assert(size > 0);
      BN_MPI_CALL(Isend(buffer,
                        numItems*sizeof(T),MPI_BYTE,
                        // 1,MPI_INT,
                        toRank,0x123+tag,comm,&req));
    }
    
    /*! master-side of a gather where clietn gathers a fixed number
      of itmes from each rank */
    template<typename T>
    inline void Comm::masterGather(// where we'll receive into - for ALL ranks
                                   T *recvBuffer,
                                   // what we're sending (this rank's data only)
                                   const T *sendBuffer, int numItemsSentOnEachRank)
    {
      BN_MPI_CALL(Gather(sendBuffer,numItemsSentOnEachRank*sizeof(T),MPI_BYTE,
                          recvBuffer,numItemsSentOnEachRank*sizeof(T),MPI_BYTE,
                          0,comm));
    }
    
    /*! client-side of a gather where each client send a fixed number
      of items to the master */
    template<typename T>
    inline void Comm::masterGather(// what we're sending (this rank's data only)
                                   const T *sendBuffer, int numItemsSentOnEachRank)
    {
      BN_MPI_CALL(Gather(sendBuffer,numItemsSentOnEachRank*sizeof(T),MPI_BYTE,
                          nullptr,numItemsSentOnEachRank*sizeof(T),MPI_BYTE,
                          0,comm));
    }
    

  }
}
