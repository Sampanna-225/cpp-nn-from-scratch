#include<iostream>
#include<stdexcept>
#include<optional>// This makes that it can return something or nothing at all
#include<vector>
#include<cmath>

using namespace std;

class Tensor2D
{
private:
    int ro , co;
    vector<float> data;
    Tensor2D(vector<float> d , int r , int c): data(move(d)) , ro(r) , co(c){}
public:
    //static makes it that the class itself can used before 
    static optional<Tensor2D> create(vector<float> d, int r , int c){ // create is just a func name
        if ((r*c) != d.size())
        {
            return nullopt; // Object never constructed just empty
        }
        return Tensor2D(d , r , c);
    }
    
    int row() const{
        return ro;
    }

    int col() const{
        return co;
    }

    vector<float> value() const{
        return data;
    }
};

class Dense_Layer{
private:
    const Tensor2D& x, y;
    int hs;
    vector<float> w1 , w2 , b1 , b2;

    
    
    
public:
    Dense_Layer(const Tensor2D& i , const Tensor2D& o , int hid  ):
        x(i),
        y(i), 
        hs(hid), 
        w1((i.col()*hs), 0.00f),
        b1(hs, 0.00f),
        b2(o.col(), 0.00f),
        w2((hs*o.col()), 0.00f)
    {}

    vector<float> tempx = x.value();
        
    
    void RelU(){
        for(float& i : tempx){
            if( i < 0.00f){
                i = 0.00f;
            }
        }
    } 

    vector<float> dot(const vector<float>& w) const{
        int r = 0 , c = 0;
        float sum = 0.00f;
        vector<float> d;
        for(const float& a : tempx){
            sum += a*w[r + c*x.col()];
            c++;
            if((c+1) % x.col() == 0){
                d.emplace_back(sum);
                r++;
            }
        }
        return d;
    }

    void vadd(vector<float>& a , vector<float>& b ){
        int r = 0 , c = 0;
        if(!(a.empty())){
            for(float& t : a){
                t = t + b[c];
                c++;
                if((c+1) % x.col() == 0){
                    c = 0;
                }
            }
        }
        else{
            throw invalid_argument("Sorry Nothing to add to");
        }
    }

    float max(const vector<float>& a) const{
        float m = a[0] ;
        if(a.empty()){
            throw invalid_argument("Argument empty");
        }
        else{
            for (const float& t : a)
            {
                if(m < t){
                    m = t;
                }
            }
        
            return m;
        }
    }


    vector<float> softmax(){
        
    }


    vector<float> forward(){

    }
};


int main(){

    return 0;
}