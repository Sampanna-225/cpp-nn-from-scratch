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
        y(o), 
        hs(hid), 
        w1((i.col()*hs), 0.00f),
        b1(hs, 0.00f),
        b2(o.col(), 0.00f),
        w2((hs*o.col()), 0.00f)
    {}

    vector<float> tempx = x.value();
        
    
    void RelU(vector<float>& x1){
        for(float& i : x1){
            if( i < 0.00f){
                i = 0.00f;
            }
        }
    } 

    vector<float> dot(vector<float>& vec,const vector<float>& w , int in_size, int out_size) const {
        int r = 0 , c = 0;
        float sum = 0.00f;
        vector<float> d;
        for(r = 0 ; r < out_size ; r ++){
            sum = 0.00f;
            for( c = 0 ; c < in_size ; c++){
                sum += vec[c] * w[c + r*in_size]; // vec is only affected by c so it never overflows

            }
            d.emplace_back(sum);
        }
        return d;
    }

    void vadd(vector<float>& a , vector<float>& b ,int size){
        int c = 0;
        if(!(a.empty())){
            for(float& t : a){
                t = t + b[c];
                c++;
                if(c % size == 0){
                    c = 0;
                }
            }
        }
        else{
            throw invalid_argument("Sorry Nothing to add to");
        }
    }

    float max(const vector<float>& a) const{
        
        if(a.empty()){
            throw invalid_argument("Argument empty");
        }
        else{
            float m = a[0] ;
            for (const float& t : a)
            {
                if(m < t){
                    m = t;
                }
            }
        
            return m;
        }
    }


    void softmax(vector<float>& x1) {
        float mx = max(x1) , sume = 0;
        for(const float& t : x1){
            sume += exp(t-mx);
        }
        for(float& t : x1){
            t = exp(t-mx)/sume;
        }
    }


    vector<float> forward(){
        vector<float> x1 = dot(tempx , w1 , x.col() , hs);
        vadd( x1, b1 , hs); // matching b1s size (hs)
        RelU(x1); 

        vector<float> x2 = dot(x1 , w2 , hs , y.col());
        vadd(x2 , b2, y.col());// matching b2s size (y.col)
        softmax(x2);

        return x2;
    }

    vector<float> show(){
        return tempx;
    }
};


int main(){
    auto x = Tensor2D::create({1.0f, 2.0f}, 1, 2);
    auto y = Tensor2D::create({0.0f, 1.0f, 0.0f}, 1, 3);

    if (x && y) {
        Dense_Layer nn(*x, *y, 4); // 2 inputs -> 4 hidden -> 3 outputs
        vector<float> out = nn.forward();

        for (float val : out) {
            cout << val << " ";
        }
        cout << endl; // Outputs: 0.333333 0.333333 0.333333
    }
    return 0;
}