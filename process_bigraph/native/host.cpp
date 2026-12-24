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
int main(int argc,char**argv){
 try{
  if(argc!=3)throw std::runtime_error("usage: viva-native-host compiled.plan trajectory.csv");
  std::ofstream output(argv[2]);if(!output)throw std::runtime_error("cannot open trajectory output");
  std::ifstream plan(argv[1]);std::string tag,format;if(!(plan>>tag>>format)||tag!="format"||format!="viva-native-plan/1")throw std::runtime_error("plan format mismatch");
  uint64_t block=0,blocks=0;std::map<std::string,std::unique_ptr<Module>> mods;std::vector<std::string> proc,steps;
  std::vector<Wire>wires;std::vector<Observation> obs;
  while(plan>>tag){
   if(tag=="clock")plan>>block>>blocks;
   else if(tag=="module"){
    std::string id,role,lib,cfg;plan>>id>>role>>std::quoted(lib)>>std::quoted(cfg);
    if(mods.count(id)||(role!="process"&&role!="step"))throw std::runtime_error("bad module");
    mods[id]=std::make_unique<Module>(lib,cfg,role);(role=="process"?proc:steps).push_back(id);
   }else if(tag=="wire"){
    Wire w;plan>>w.source>>w.out>>w.target>>w.in>>w.epoch>>w.dtype>>w.rank;
    if(w.rank>4)throw std::runtime_error("wire rank");for(uint32_t i=0;i<w.rank;++i)plan>>w.shape[i];wires.push_back(w);
   }else if(tag=="observe"){Observation o;plan>>o.label>>o.source>>o.port;obs.push_back(o);}
   else throw std::runtime_error("unknown plan record "+tag);
   if(!plan)throw std::runtime_error("malformed plan");
  }
  if(!block||!blocks||blocks>UINT64_MAX/block||proc.empty())throw std::runtime_error("invalid clock");
  auto get=[&](const std::string&id)->Module&{auto it=mods.find(id);if(it==mods.end())throw std::runtime_error("unknown module "+id);return *it->second;};
  // Producer view is borrowed only during synchronous bind. Consumers must copy or consume before return.
  auto send=[&](const Wire&w,uint64_t t){auto v=get(w.source).read(w.out);if(v.generation!=t||v.dtype!=w.dtype||v.rank!=w.rank)throw std::runtime_error("wire epoch/type mismatch");for(uint32_t i=0;i<v.rank;++i)if(v.shape[i]!=w.shape[i])throw std::runtime_error("wire shape mismatch");get(w.target).bind(w.in,v);};
  for(auto&w:wires){auto&target=get(w.target);get(w.source);if((target.role=="process"&&w.epoch!="previous")||(target.role=="step"&&w.epoch!="current"))throw std::runtime_error("bad wire epoch");}
  output<<"ticks";for(auto&o:obs){get(o.source);output<<','<<o.label;}output<<'\n'<<std::setprecision(17);
  auto start=std::chrono::steady_clock::now();
  for(uint64_t i=0;i<blocks;++i){
   uint64_t t=i*block,end=t+block;
   // Read previous process barrier BEFORE advancing any process; bind must consume/copy.
   for(auto&w:wires)if(w.epoch=="previous")send(w,t);
   for(auto&id:proc)get(id).advance(t,end);
   // Steps arrive in compiler-proven topological order; current inputs must report end generation.
   for(auto&id:steps){for(auto&w:wires)if(w.target==id&&w.epoch=="current")send(w,end);get(id).advance(t,end);}
   output<<end;for(auto&o:obs){auto v=get(o.source).read(o.port);if(v.generation!=end||v.rank!=0||v.bytes!=8)throw std::runtime_error("readout not scalar/current");output<<',';if(v.dtype==VIVA_I64)output<<*static_cast<const int64_t*>(v.data);else output<<*static_cast<const double*>(v.data);}output<<'\n';
  }
  std::cerr<<"execution_seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<'\n';return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}
