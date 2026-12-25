// Native target for a static, uniform-barrier subset of Process Bigraphs.
// Plan records are emitted by native_plan.py, never inferred from simulator code.
#include "viva_module.h"
#include <dlfcn.h>
#include <chrono>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>
#include <map>
#include <memory>
#include <cstring>
#include <limits>
#include <cmath>
#include <set>
#include <filesystem>
#include <cctype>
#include <algorithm>
struct Module{
 const viva_module_v1 *api=nullptr; void *lib=nullptr,*state=nullptr; char error[2048]={};std::string role;
 Module(const std::string& library,const std::string& cfg,const std::string& r):role(r){
  try{
   lib=dlopen(library.c_str(),RTLD_NOW|RTLD_LOCAL);if(!lib)throw std::runtime_error(dlerror());
   auto get=reinterpret_cast<viva_get_module_fn>(dlsym(lib,"viva_get_module_v1"));if(!get)throw std::runtime_error("missing ABI entry point");
   api=get();if(!api||api->abi_version!=1||api->struct_size<sizeof(viva_module_v1)||!api->create||!api->advance||!api->read||!api->bind||!api->close)throw std::runtime_error("unsupported ABI");
   state=api->create(cfg.c_str(),error,sizeof error);if(!state)throw std::runtime_error(error);
  }catch(...){if(lib)dlclose(lib);throw;}
 }
 ~Module(){if(state)api->close(state);if(lib)dlclose(lib);}
 void advance(uint64_t begin,uint64_t end){if(api->advance(state,begin,end,error,sizeof error))throw std::runtime_error(error);}
 viva_view read(const std::string&port){
   viva_view v{};if(api->read(state,port.c_str(),&v,error,sizeof error))throw std::runtime_error(error);
   if(v.rank>4||!v.data||(v.dtype!=VIVA_F64&&v.dtype!=VIVA_I64))throw std::runtime_error("invalid view");
   uint64_t nelem=1;for(uint32_t k=0;k<v.rank;++k){if(!v.shape[k]||nelem>UINT64_MAX/v.shape[k])throw std::runtime_error("bad shape");nelem*=v.shape[k];}
   if(nelem>UINT64_MAX/8||v.bytes!=nelem*8)throw std::runtime_error("invalid view length");
   return v;
 }
 void bind(const std::string&port,const viva_view&v){if(api->bind(state,port.c_str(),&v,error,sizeof error))throw std::runtime_error(error);}
};
struct Wire{std::string source,out,target,in,epoch;uint32_t dtype,rank;uint64_t shape[4]{};};
struct Observation{std::string label,source,port;};
struct Signature {uint32_t dtype=0,rank=0;uint64_t shape[4]{};};
uint64_t nelem(const Signature&s){if(s.rank>4||(s.dtype!=VIVA_I64&&s.dtype!=VIVA_F64))throw std::runtime_error("invalid signature");uint64_t n=1;for(unsigned j=0;j<s.rank;++j){if(!s.shape[j]||n>UINT64_MAX/s.shape[j])throw std::runtime_error("bad shape");n*=s.shape[j];}if(n>SIZE_MAX/8)throw std::runtime_error("oversized view");return n;}
struct Initial {Signature sig;std::vector<int64_t> ints;std::vector<double> floats;
 viva_view view(uint64_t generation=0)const {viva_view v{};v.dtype=sig.dtype;v.rank=sig.rank;std::copy(sig.shape,sig.shape+4,v.shape);v.bytes=nelem(sig)*8;v.generation=generation;v.data=sig.dtype==VIVA_I64?(const void*)ints.data():(const void*)floats.data();return v;}};
struct Snapshot {std::string label,source,port;Signature sig;};
void signature(std::istream&in,Signature&s){in>>s.dtype>>s.rank;if(s.rank>4)throw std::runtime_error("bad rank");for(unsigned j=0;j<s.rank;++j)in>>s.shape[j];nelem(s);}
void validate(const viva_view&v,uint64_t tick,uint32_t dtype,uint32_t rank,const uint64_t*shape){if(v.generation!=tick||v.dtype!=dtype||v.rank!=rank)throw std::runtime_error("wire epoch/type mismatch");for(unsigned j=0;j<rank;++j)if(v.shape[j]!=shape[j])throw std::runtime_error("wire shape mismatch");}
bool token(const std::string&s){return !s.empty()&&std::all_of(s.begin(),s.end(),[](unsigned char c){return std::isalnum(c)||c=='-'||c=='_'||c=='.';});}
int main(int argc,char**argv){
 try{
  if(argc!=3)throw std::runtime_error("usage: viva-native-host compiled.plan trajectory.csv");
  std::ofstream output(argv[2]);if(!output)throw std::runtime_error("cannot open trajectory output");
  std::ifstream plan(argv[1]);std::string tag,format;if(!(plan>>tag>>format)||tag!="format"||format!="viva-native-plan/1")throw std::runtime_error("plan format mismatch");
  uint64_t block=0,blocks=0;std::string transfer="freeze";uint64_t frozen_bytes=0,borrowed_bytes=0,previous_bytes=0,current_bytes=0;std::map<std::string,std::unique_ptr<Module>> mods;std::vector<std::string> proc,steps;
  std::vector<Wire>wires;std::vector<Observation> obs;std::vector<Snapshot> snapshots;
  std::map<std::pair<std::string,std::string>,Initial> initials;
  while(plan>>tag){
   if(tag=="clock")plan>>block>>blocks;
   else if(tag=="transfer"){plan>>transfer;if(transfer!="freeze"&&transfer!="borrow-safe")throw std::runtime_error("bad transfer policy");}
   else if(tag=="module"){
    std::string id,role,lib,cfg;plan>>id>>role>>std::quoted(lib)>>std::quoted(cfg);
    if(mods.count(id)||(role!="process"&&role!="step"))throw std::runtime_error("bad module");
    mods[id]=std::make_unique<Module>(lib,cfg,role);(role=="process"?proc:steps).push_back(id);
   }else if(tag=="wire"){
    Wire w;plan>>w.source>>w.out>>w.target>>w.in>>w.epoch>>w.dtype>>w.rank;
    if(w.rank>4)throw std::runtime_error("wire rank");for(uint32_t i=0;i<w.rank;++i)plan>>w.shape[i];wires.push_back(w);
   }else if(tag=="initial"||tag=="initial_file"){
    std::string source,port;plan>>source>>port;Initial i;signature(plan,i.sig);auto n=nelem(i.sig);
    if(i.sig.dtype==VIVA_I64)i.ints.resize(n);else i.floats.resize(n);
    if(tag=="initial_file"){
     std::string path;plan>>std::quoted(path);
     uint16_t endian=1;if(*reinterpret_cast<unsigned char*>(&endian)!=1)throw std::runtime_error("binary initial requires little endian");
     std::ifstream f(path,std::ios::binary|std::ios::ate);
     if(!f||f.tellg()!=std::streamoff(n*8))throw std::runtime_error("initial file size");
     f.seekg(0);char*dest=i.sig.dtype==VIVA_I64?reinterpret_cast<char*>(i.ints.data()):reinterpret_cast<char*>(i.floats.data());
     if(!f.read(dest,n*8))throw std::runtime_error("initial file read");
    }else if(i.sig.dtype==VIVA_I64){for(auto&v:i.ints)plan>>v;}else{for(auto&v:i.floats)plan>>v;}
    for(auto v:i.floats)if(!std::isfinite(v))throw std::runtime_error("nonfinite initial");
    if(!initials.emplace(std::make_pair(source,port),std::move(i)).second)throw std::runtime_error("duplicate initial snapshot");
   }else if(tag=="observe"){Observation o;plan>>o.label>>o.source>>o.port;obs.push_back(o);}
   else if(tag=="snapshot"){Snapshot o;plan>>o.label>>o.source>>o.port;signature(plan,o.sig);if(!token(o.label))throw std::runtime_error("invalid snapshot label");snapshots.push_back(o);}
   else throw std::runtime_error("unknown plan record "+tag);
   if(!plan)throw std::runtime_error("malformed plan");
  }
  if(!block||!blocks||blocks>UINT64_MAX/block||proc.empty())throw std::runtime_error("invalid clock");
  auto get=[&](const std::string&id)->Module&{auto it=mods.find(id);if(it==mods.end())throw std::runtime_error("unknown module "+id);return *it->second;};
  // Producer view is borrowed only during synchronous bind. Consumers must copy or consume before return.
  auto send=[&](const Wire&w,uint64_t t){
   // Generation zero is sourced from the explicit audited store defaults,
   // not uninitialized module memory (in particular, not a Step output).
   auto v=(t==0&&w.epoch=="previous")?initials.at({w.source,w.out}).view():get(w.source).read(w.out);
   validate(v,t,w.dtype,w.rank,w.shape);current_bytes+=v.bytes;get(w.target).bind(w.in,v);
  };
  std::vector<const Wire*> previous;std::map<std::string,std::vector<const Wire*>> current;
  std::set<std::pair<std::string,std::string>> used,needed;
  for(auto&w:wires){auto&target=get(w.target);get(w.source);
   if(!used.emplace(w.target,w.in).second)throw std::runtime_error("duplicate input");
   if((target.role=="process"&&w.epoch!="previous")||(target.role=="step"&&w.epoch!="current"))throw std::runtime_error("bad wire epoch");
   if(w.epoch=="previous"){
    auto key=std::make_pair(w.source,w.out);needed.insert(key);auto it=initials.find(key);if(it==initials.end())throw std::runtime_error("missing generation-zero snapshot");
    validate(it->second.view(),0,w.dtype,w.rank,w.shape);previous.push_back(&w);
   }else current[w.target].push_back(&w);
  }
  if(initials.size()!=needed.size())throw std::runtime_error("unused initial snapshot");
  std::set<std::string> available(proc.begin(),proc.end());
  for(auto&id:steps){for(auto*w:current[id])if(!available.count(w->source))throw std::runtime_error("invalid Step order");available.insert(id);}
  std::set<std::string> snapshot_labels;
  for(auto&o:snapshots){get(o.source);if(!snapshot_labels.insert(o.label).second)throw std::runtime_error("duplicate snapshot label");}
  output<<"ticks";for(auto&o:obs){get(o.source);output<<','<<o.label;}output<<'\n'<<std::setprecision(17);
  // Freeze all previous outputs before ANY bind. A legal provider may
  // mutate resident memory from bind, so reading and binding interleaved
  // would make feedback depend on module order.
  std::map<std::pair<std::string,std::string>,Initial> frozen;
  // Source that receives no previous-phase bind cannot be mutated in this
  // phase. Borrow it directly until synchronous bind returns. Sources which
  // may themselves be bound (including self feedback) still freeze first.
  std::set<std::string> bind_targets;
  for(auto*w:previous)bind_targets.insert(w->target);
  for(auto&key:needed){if(transfer=="borrow-safe"&&!bind_targets.count(key.first))continue;Initial b;b.sig=initials.at(key).sig;auto n=nelem(b.sig);
   if(b.sig.dtype==VIVA_I64)b.ints.resize(n);else b.floats.resize(n);frozen.emplace(key,std::move(b));}
  auto start=std::chrono::steady_clock::now();
  for(uint64_t i=0;i<blocks;++i){
   uint64_t t=i*block,end=t+block;
   // Read previous process barrier BEFORE advancing any process; bind must consume/copy.
   if(t!=0)for(auto&kv:frozen){auto&key=kv.first;auto&b=kv.second;auto v=get(key.first).read(key.second);
    validate(v,t,b.sig.dtype,b.sig.rank,b.sig.shape);
    void*dest=b.sig.dtype==VIVA_I64?(void*)b.ints.data():(void*)b.floats.data();std::memcpy(dest,v.data,v.bytes);frozen_bytes+=v.bytes;}
   for(auto*w:previous){auto key=std::make_pair(w->source,w->out);viva_view v{};
    if(t==0)v=initials.at(key).view();
    else if(frozen.count(key))v=frozen.at(key).view(t);
    else {v=get(w->source).read(w->out);borrowed_bytes+=v.bytes;}
    validate(v,t,w->dtype,w->rank,w->shape);previous_bytes+=v.bytes;get(w->target).bind(w->in,v);}
   for(auto&id:proc)get(id).advance(t,end);
   // Steps arrive in compiler-proven topological order; current inputs must report end generation.
   for(auto&id:steps){for(auto*w:current[id])send(*w,end);get(id).advance(t,end);}
   output<<end;for(auto&o:obs){auto v=get(o.source).read(o.port);if(v.generation!=end||v.rank!=0||v.bytes!=8)throw std::runtime_error("readout not scalar/current");output<<',';if(v.dtype==VIVA_I64)output<<*static_cast<const int64_t*>(v.data);else output<<*static_cast<const double*>(v.data);}output<<'\n';
  }
  for(auto&o:snapshots){auto v=get(o.source).read(o.port);validate(v,blocks*block,o.sig.dtype,o.sig.rank,o.sig.shape);
   auto path=std::filesystem::path(argv[2]).parent_path()/("snapshot-"+o.label+".bin");std::ofstream f(path,std::ios::binary);
   if(!f.write(static_cast<const char*>(v.data),v.bytes))throw std::runtime_error("snapshot write failed");}
  std::cerr<<"execution_seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<'\n';
  std::cerr<<"host_frozen_bytes="<<frozen_bytes<<" host_previous_borrowed_bytes="<<borrowed_bytes<<" previous_bind_bytes="<<previous_bytes<<" current_bind_bytes="<<current_bytes<<'\n';return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}
