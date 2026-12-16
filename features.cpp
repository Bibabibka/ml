#include <unordered_set>
#include <array>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <tuple>
#include <unordered_map>
#include <vector>
using namespace std;

struct Item {
    int id, category, location, region;
    auto group() const { return pair(category, region); }
};
struct Event { int user, id, type, time; };
struct Query { int user, anchor; };

template<class T, class F>
void scan(string name, F process) {
    ifstream file("public_dataset/" + name + ".bin", ios::binary);
    file.exceptions(ios::badbit);
    if (!file) throw runtime_error(name);
    T row;
    while (file.read(reinterpret_cast<char*>(&row), sizeof row)) process(row);
    if (file.gcount()) throw runtime_error("Incomplete record");
}


constexpr int day=86400;
struct Stats {
    int views=0, fav=0, msg=0, week=0, recent=0, hour=0, msgDay=0;
    int first=0, last=-3000000, pop=0;
    void add(Event e,int age){
        views+=e.type==0;
        fav+=e.type==1;
        msg+=e.type==2;
        week+=age<7*day;
        recent+=age<day;
        hour+=age<3600;
        msgDay+=age<day && e.type==2;
        first=min(first,e.time);
        last=max(last,e.time);
        pop+=(e.type==2?12:e.type==1?5:1)*(age<21600?8:age<day?4:age<7*day?2:1);
    }
};
struct Candidate {
    int views=0, fav=0, last=-3000000, position=0;
    bool sent=false;
    float co=0, anchor=0, close=0, transitions=0, similarity=0, strength=0;
};
struct Row {
    int query,id,label,total;
    float x[28];
};

void neighbors(int seed,int buyer,bool anchor,const vector<Event>& events,
               const vector<int>& offsets,const vector<int>& positions,
               const vector<Item>& items,const vector<Stats>& stats,
               unordered_map<int,Candidate>& candidates,int cutoff){
    const float weight=(anchor?1.5f:1.f)/sqrtf(1+stats[seed].views);
    for(int k=offsets[seed];k<offsets[seed+1];k++){
        int pos=positions[k];
        Event source=events[pos];
        if(source.user==buyer) continue;
        for(int j=max(0,pos-12);j<min(int(events.size()),pos+13);j++){
            Event e=events[j];
            if(e.user!=source.user || e.time>cutoff || e.id==seed) continue;
            int gap=abs(e.time-source.time);
            if(gap>7200 || items[e.id].group()!=items[seed].group()) continue;
            auto& c=candidates[e.id];
            c.co++;
            c.anchor+=anchor;
            c.close+=gap<300;
            c.transitions+=e.type==2 && j>pos;
            c.strength+=weight*(1+2*e.type)/(1+gap/900.f);
        }
    }
}

int main(int argc,char** argv){
    if(argc!=2) return 1;
    int days=stoi(argv[1]), cutoff=-days*day;
    vector<Item> items;
    scan<Item>("catalog", [&](Item item){ items.push_back(item); });
    vector<Query> queries;
    unordered_map<int,pair<int,int>> ranges;
    scan<Query>("requests_extra",[&](Query q){
        queries.push_back(q);
        ranges.try_emplace(q.user);
    });
    vector<Event> events;
    events.reserve(78000000);
    vector<Stats> stats(items.size());
    vector<int> offsets(items.size()+1);
    scan<Event>("events",[&](Event e){
        events.push_back(e);
        if(e.time<=cutoff){
            stats[e.id].add(e,cutoff-e.time);
            if(e.type==0) offsets[e.id+1]++;
        }
    });
    for(int i=1;i<offsets.size();i++) offsets[i]+=offsets[i-1];
    vector<int> positions(offsets.back());
    auto cursor=offsets;
    for(int i=0,j;i<events.size();i=j){
        j=i;
        while(j<events.size() && events[j].user==events[i].user){
            auto e=events[j];
            if(e.type==0 && e.time<=cutoff) positions[cursor[e.id]++]=j;
            j++;
        }
        auto it=ranges.find(events[i].user);
        if(it!=ranges.end()) it->second={i,j};
    }
    map<pair<int,int>,vector<int>> pools;
    for(int i=0,j;i<items.size();i=j){
        j=i+1;
        while(j<items.size() && items[j].group()==items[i].group()) j++;
        auto& v=pools[items[i].group()];
        for(int k=i;k<j;k++) v.push_back(k);
        partial_sort(v.begin(),v.begin()+min<size_t>(120,v.size()),v.end(),[&](int a,int b){
            return pair(stats[a].pop,a)>pair(stats[b].pop,b);
        });
    }
    ofstream out("cache/features_"+to_string(days)+".bin",ios::binary);
    out.exceptions(ios::badbit|ios::failbit);
    unordered_set<int> used;
    int count=0;
    for(int q=0;q<queries.size();q++){
        auto [user,a]=queries[q];
        auto [start,end]=ranges.at(user);
        if(days){
            if(!used.insert(user).second) continue;
            a=-1; int latest=-3000000;
            for(int j=start;j<end;j++)
                if(events[j].time<=cutoff && events[j].type==0 &&
                   (a<0 || events[j].time>latest || (events[j].time==latest && items[events[j].id].id>items[a].id))){
                    a=events[j].id; latest=events[j].time;
                }
            if(a<0) continue;
        }
        auto group=items.at(a).group();
        unordered_map<int,Candidate> candidates;
        unordered_set<int> truth;
        vector<int> seeds{a};
        int seen=0,messages=0;
        for(int j=end-1;j>=start;j--){
            Event e=events[j];
            if(items[e.id].group()!=group) continue;
            if(e.time>cutoff){
                if(e.time<=cutoff+day && e.type==2 && e.id!=a) truth.insert(e.id);
                continue;
            }
            auto& c=candidates[e.id];
            if(!c.position) c.position=++seen;
            if(seeds.size()<4 && e.type==0 && find(seeds.begin(),seeds.end(),e.id)==seeds.end())
                seeds.push_back(e.id);
            c.views+=e.type==0;
            c.fav+=e.type==1;
            c.sent|=e.type==2;
            messages+=e.type==2;
            c.last=max(c.last,e.time);
            if(c.sent) truth.erase(e.id);
        }
        if(days && truth.empty()) continue;
        for(int seed:seeds)
            neighbors(seed,user,seed==a,events,offsets,positions,items,stats,candidates,cutoff);
        int n=0;
        for(int i:pools.at(group)){
            if(i!=a && !candidates[i].sent && ++n==100) break;
        }
        vector<pair<float,int>> order;
        for(auto& [i,c]:candidates){
            if(i==a || c.sent) continue;
            const auto& s=stats[i];
            c.similarity=c.strength/sqrtf(s.views+2);
            float prior=0.25f*log1pf(s.pop)+0.6f*(items[i].location==items[a].location);
            float score=prior+3*log1pf(10*c.similarity)+log1pf(c.transitions);
            if(c.position) score+=8+2*c.fav-log1pf((cutoff-c.last)/3600.f);
            order.emplace_back(score,i);
        }
        size_t limit=min<size_t>(100,order.size());
        partial_sort(order.begin(),order.begin()+limit,order.end(),greater<>());
        for(int k=0;k<limit;k++){
            auto [score,i]=order[k];
            auto& c=candidates.at(i);
            const auto& s=stats[i];
            Row row{q,items[i].id,int(truth.count(i)),int(truth.size())};
            auto hours=[&](int t){return (cutoff-t)/3600.f;};
            array<float,28> x={
                float(c.views),float(c.fav),hours(c.last),float(c.position),
                c.co,c.anchor,c.close,c.transitions,c.similarity,c.strength,
                float(s.views),float(s.fav),float(s.msg),float(s.week),float(s.recent),
                float(s.hour),float(s.msgDay),hours(s.first),hours(s.last),
                (s.msg+0.5f)/(s.views+10),float(s.recent)/(1+s.week),
                float(items[i].location==items[a].location),float(seen),float(messages),
                float(s.pop),float(k),score,float(stats[a].views)};
            copy(x.begin(),x.end(),row.x);
            out.write(reinterpret_cast<char*>(&row),sizeof row);
        }
        count++;
        if(count%50000==0) cerr<<count<<" queries\n";
    }
    cerr<<"day "<<days<<" queries "<<count<<"\n";
}
